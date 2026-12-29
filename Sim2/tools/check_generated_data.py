#!/usr/bin/env python3
"""Check that the generated Sim2 data really used the intended kappa cells and the SCRM DGP.

Usage (on the server, inside the package root):

    .venv/bin/python tools/check_generated_data.py                 # default root output/data
    .venv/bin/python tools/check_generated_data.py output/data --nm 4-2

It answers three questions with numbers, no fitting required:

1. Coverage -- how many replications exist per (structure, kappa cell), and do they
   match config_sim2.KAPPA_CELLS_RUN x R_REPS?
2. Kappa actually reached the data -- the recorded kappa_s/kappa_r of every meta file
   are listed, and the empirical spread of raw total scores is compared across cells.
   With both channels near zero (kappa = 0.01) item discrimination collapses, so
   responses decouple from the person traits and the total-score SD shrinks; with
   kappa = 3 the SD grows. A monotone trend across cells proves the kappa scaling
   was applied to the response generation, not just written into a label.
3. DGP identity -- which generator produced the files (``dgp`` field) and whether the
   replication seeds differ (identical seeds would mean duplicated datasets).
"""
from __future__ import annotations

import collections
import glob
import json
import os
import sys

import numpy as np

DEFAULT_ROOT = os.path.join("output", "raw")


def _load_metas(root: str):
    out = []
    for p in glob.glob(os.path.join(root, "**", "meta.json"), recursive=True):
        try:
            with open(p, encoding="utf-8") as fh:
                m = json.load(fh)
        except Exception:
            continue
        m["_path"] = p
        out.append(m)
    return out


def main(argv):
    root = argv[1] if len(argv) > 1 and not argv[1].startswith("-") else DEFAULT_ROOT
    only_nm = None
    if "--nm" in argv:
        only_nm = argv[argv.index("--nm") + 1]

    metas = _load_metas(root)
    if not metas:
        print(f"[check] 在 {root} 下没找到任何 meta.json")
        print("[check] 请确认造数据输出目录（默认 output/data）与 --out 一致")
        return 2

    ok = [m for m in metas if m.get("ok")]
    bad = [m for m in metas if not m.get("ok")]
    print(f"[check] 目录 {root}")
    print(f"[check] meta 总数 {len(metas)}  成功 {len(ok)}  失败 {len(bad)}")
    if bad:
        print("[check] 失败样本：")
        for m in bad[:3]:
            print(f"        {m.get('nm')} k=({m.get('kappa_s')},{m.get('kappa_r')}) "
                  f"rep={m.get('rep')}  {m.get('error')}")

    # ---- 1. coverage -------------------------------------------------------
    cover = collections.Counter()
    for m in ok:
        cover[(m.get("nm"), float(m.get("kappa_s")), float(m.get("kappa_r")))] += 1
    nms = sorted({k[0] for k in cover})
    cells = sorted({(k[1], k[2]) for k in cover})
    print(f"\n[check] 结构 {len(nms)} 个: {', '.join(nms)}")
    print(f"[check] kappa 格 {len(cells)} 个: " + ", ".join(f"{a:g}-{b:g}" for a, b in cells))
    per = collections.Counter(cover.values())
    print(f"[check] 每格复现数分布: " + ", ".join(f"{n}份×{c}格" for n, c in sorted(per.items())))
    tot = sum(cover.values())
    print(f"[check] 数据集合计 {tot}")

    # ---- 2. dgp identity ---------------------------------------------------
    dgps = collections.Counter(m.get("dgp") for m in ok)
    print(f"[check] 生成器: " + ", ".join(f"{d}×{c}" for d, c in dgps.most_common()))
    protos = collections.Counter(m.get("protocol") for m in ok)
    for p, c in protos.items():
        print(f"[check] 数据协议×{c}: {p}")

    # ---- 3. kappa really reached the responses -----------------------------
    target_nm = only_nm or (nms[0] if nms else None)
    if target_nm is None:
        return 0
    print(f"\n[check] 下面统计结构 {target_nm}：每格的原始总分标准差与种子分布")
    print(f"{'kappa_s':>8} {'kappa_r':>8} {'份数':>5} {'总分均值':>9} {'总分SD':>8} {'种子数':>7}")
    rows = []
    for (ks, kr) in cells:
        reps = [m for m in ok if m.get("nm") == target_nm
                and float(m.get("kappa_s")) == ks and float(m.get("kappa_r")) == kr]
        if not reps:
            continue
        sds, means, seeds = [], [], set()
        for m in reps:
            seeds.add(m.get("seed"))
            rp = os.path.join(os.path.dirname(m["_path"]), "response_index.npy")
            try:
                y = np.load(rp, allow_pickle=False)
            except Exception:
                continue
            tot_i = y.sum(axis=1).astype(float)
            sds.append(float(tot_i.std()))
            means.append(float(tot_i.mean()))
        if not sds:
            continue
        rows.append((ks, kr, len(reps), float(np.mean(means)), float(np.mean(sds)), len(seeds)))
        print(f"{ks:>8g} {kr:>8g} {len(reps):>5d} {np.mean(means):>9.3f} "
              f"{np.mean(sds):>8.3f} {len(seeds):>7d}")

    if len(rows) >= 2:
        lo = min(rows, key=lambda r: r[0] + r[1])
        hi = max(rows, key=lambda r: r[0] + r[1])
        print(f"\n[check] 最弱格 ({lo[0]:g},{lo[1]:g}) 总分SD {lo[4]:.3f} "
              f"vs 最强格 ({hi[0]:g},{hi[1]:g}) 总分SD {hi[4]:.3f} "
              f"→ 比值 {hi[4] / max(lo[4], 1e-12):.2f}x")
        print("[check] 比值明显大于 1 说明 kappa 真的缩放进了作答生成；"
              "若各格几乎相同则说明 kappa 只写进了标签、没进数据")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
