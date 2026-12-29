#!/usr/bin/env python
"""4-2 的原始通道参数：Sim2 真值到底长什么样，离 SCRM-Linear 有多远。

只读，不重跑仿真、不重跑拟合。三段：

  A. 逐题原始打印：某一 rep 的 20 道题，A_s 的 4 个档位值、R_r 的 5 个档位值、相邻增量、斜率、步长比。
  B. 形状 vs 斜率分解：把每题的通道效应投影到 SCRM-Linear 唯一能表达的那一列上，
     算出"逐题自由斜率 + 固定等步形状"能解释多少、"全卷共用一个斜率"又损失多少。
  C. DGP 的硬上限：U(0.3,1.5) 的天花板在哪（首步占比最大只能到多少）。

用法：python3 05_sim2_raw_channel_params.py [--dump-cell 1 1] [--dump-rep 0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(".")
SIM = BASE / "new-results" / "Simulation_2_Channel_Strength"
OUT = SIM / "output"
RAW = BASE / "results" / "raw" / "S5" / "raw" / "4-2"

sys.path.insert(0, str(BASE / "results" / "package" / "fitting_package"))
sys.path.insert(0, str(BASE / "new-results" / "scrm_pkg"))
sys.path.append(str(BASE / "new-results" / "Empirical_Analysis" / "code"))  # native_shim

from config import homogeneous_design  # noqa: E402
from estimators.scrm_r.models_ar import make_scrm_r_specs  # noqa: E402
from estimators.scrm_r.models_linear import SCRM_LinearSpec  # noqa: E402

KAPPAS = ("0.01", "0.5", "1")
REPS = 100


def design():
    m_d, n_d, states = homogeneous_design(20, 2, 4)
    specs = make_scrm_r_specs(m_d, n_d, states)
    sp0 = specs[0]
    lin = SCRM_LinearSpec(2, 4, states[0])
    return specs, sp0, lin


def load_item(folder: Path, i: int, sp, key: str) -> np.ndarray:
    return np.load(folder / f"param_true_{i}.npy")[getattr(sp, key)]


# --------------------------------------------------------------------------- A
def dump_raw(cell: tuple[str, str], rep: int) -> pd.DataFrame:
    specs, sp, _ = design()
    folder = RAW / f"kappa_s{cell[0]}" / f"kappa_r{cell[1]}" / f"rep{rep:04d}"
    rows = []
    for i, spi in enumerate(specs):
        a = load_item(folder, i, spi, "A_slice")
        r = load_item(folder, i, spi, "R_slice")
        da, dr = np.diff(a), np.diff(r)
        rows.append(dict(
            item=i + 1,
            A_s="(" + ", ".join(f"{v:+.3f}" for v in a) + ")",
            A_s_steps="(" + ", ".join(f"{v:.3f}" for v in da) + ")",
            A_s_first_share=da[0] / da.sum(),
            A_s_step_ratio=da.max() / da.min(),
            A_s_span=a.max() - a.min(),
            R_r="(" + ", ".join(f"{v:+.3f}" for v in r) + ")",
            R_r_steps="(" + ", ".join(f"{v:.3f}" for v in dr) + ")",
            R_r_first_share=dr[0] / dr.sum(),
            R_r_step_ratio=dr.max() / dr.min(),
            R_r_span=r.max() - r.min(),
        ))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- B
def shape_scale_decomposition() -> pd.DataFrame:
    """把每题每题效应向量投影到 SCRM-Linear 的列上，做三分解。

    对某个通道，题 i 在该通道 8 个状态上的效应向量 a_i（s 通道用 A_s(s_j)，r 通道用 R_r(r_j)）。
    SCRM-Linear 只能表达 c * v，其中 v 是该通道的居中档位列（s 通道等步长 1.0，r 通道等步长 1.0）。

    SS_tot        = sum_i ||a_i||^2                             全部通道效应能量
    SS_shape      = sum_i ||a_i - c_i v||^2 ,  c_i 逐题自由     只有"形状必须是等步"造成的损失
    SS_scale      = sum_i ||c_i v - c_bar v||^2, c_bar 20 题共用 只有"斜率必须全卷共用"造成的损失
    其中 c_bar = argmin sum_i ||a_i - c v||^2 = sum_i c_i / 20

    于是 R2_shape_free = 1 - SS_shape/SS_tot   （逐题自由斜率的 Linear 能到多少）
         R2_shared     = 1 - (SS_shape+SS_scale)/SS_tot  （真正的 SCRM-Linear 能到多少）
    """
    specs, sp, lin = design()
    v_s = np.asarray(lin.s_centered[0], dtype=float) if np.ndim(lin.s_centered) > 1 else np.asarray(lin.s_centered, float)
    v_r = np.asarray(lin.r_centered[0], dtype=float) if np.ndim(lin.r_centered) > 1 else np.asarray(lin.r_centered, float)
    sv = np.asarray(sp.s_vals, float)
    rv = np.asarray(sp.r_vals, float)
    # 档位 -> 状态 的索引
    idx_s = [np.where(sv == u)[0] for u in np.unique(sv)]
    idx_r = [np.where(rv == u)[0] for u in np.unique(rv)]

    def to_states(curve: np.ndarray, groups) -> np.ndarray:
        out = np.zeros(sv.size, dtype=float)
        for k, ii in enumerate(groups):
            out[ii] = curve[k]
        return out

    rows = []
    for ks in KAPPAS:
        for kr in KAPPAS:
            for rep in range(REPS):
                folder = RAW / f"kappa_s{ks}" / f"kappa_r{kr}" / f"rep{rep:04d}"
                if not (folder / "param_true_0.npy").exists():
                    continue
                for ch, key, v, groups in (("s", "A_slice", v_s, idx_s), ("r", "R_slice", v_r, idx_r)):
                    A = np.array([to_states(load_item(folder, i, specs[i], key), groups)
                                  for i in range(len(specs))])
                    vv = float(v @ v)
                    c = (A @ v) / vv                       # 逐题自由斜率
                    resid_shape = A - np.outer(c, v)
                    c_bar = float(c.mean())
                    resid_scale = np.outer(c - c_bar, v)
                    ss_tot = float((A ** 2).sum())
                    ss_shape = float((resid_shape ** 2).sum())
                    ss_scale = float((resid_scale ** 2).sum())
                    if ss_tot < 1e-12:
                        continue
                    rows.append(dict(
                        kappa_s=float(ks), kappa_r=float(kr), rep=rep, channel=ch,
                        ss_tot=ss_tot, ss_shape=ss_shape, ss_scale=ss_scale,
                        R2_shape_free=1 - ss_shape / ss_tot,
                        R2_shared=1 - (ss_shape + ss_scale) / ss_tot,
                        shape_share=ss_shape / ss_tot,
                        scale_share=ss_scale / ss_tot,
                        c_cv=float(np.std(c) / np.mean(c)),
                        c_min=float(c.min()), c_max=float(c.max()),
                        cos_min=float((c / np.linalg.norm(A, axis=1) / np.sqrt(vv)).min()),
                    ))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- B2
def level_centered_decomp_channel(items: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """在"档位层面"做形状/斜率分解，剔除 sum-zero 口径差造成的记账项。

    items: [(y_i, levels_i)]，y_i 是该题该通道在各档位上的效应，levels_i 是对应的档位取值
    （不同题可以有不同的档位数，实证里 Unit1/Unit2 各题 K 并不相同）。

    形状 v_i = levels_i - mean(levels_i)（等步长线性形状）。
    c_i = <y_i,v_i>/||v_i||^2  逐题自由斜率；c = sum<y_i,v_i> / sum||v_i||^2  全卷共用斜率。
    SS_tot   = sum_i ||y_i||^2
    SS_shape = sum_i ||y_i - c_i v_i||^2          形状必须等步长造成的损失
    SS_scale = sum_i ||(c_i - c) v_i||^2          斜率必须全卷共用造成的损失
    """
    pairs = []
    for y, lv in items:
        y = np.asarray(y, float)
        lv = np.asarray(lv, float)
        if y.size != lv.size or y.size < 2:
            continue
        v = lv - lv.mean()
        if float(v @ v) < 1e-12 or float((y ** 2).sum()) < 1e-14:
            continue
        pairs.append((y, v))
    if len(pairs) < 3:
        return {}

    num = sum(float(y @ v) for y, v in pairs)
    den = sum(float(v @ v) for _, v in pairs)
    c_shared = num / den
    c = np.array([float(y @ v) / float(v @ v) for y, v in pairs])

    ss_tot = sum(float((y ** 2).sum()) for y, _ in pairs)
    ss_shape = sum(float(((y - ci * v) ** 2).sum()) for (y, v), ci in zip(pairs, c))
    ss_scale = sum(float((((ci - c_shared) * v) ** 2).sum()) for (_, v), ci in zip(pairs, c))
    return dict(n_items=len(pairs), ss_tot=ss_tot,
                R2_shape_free=1 - ss_shape / ss_tot,
                R2_shared=1 - (ss_shape + ss_scale) / ss_tot,
                shape_share=ss_shape / ss_tot,
                scale_share=ss_scale / ss_tot,
                c_cv=float(np.std(c) / np.mean(c)),
                c_min=float(c.min()), c_max=float(c.max()),
                c_shared=float(c_shared))


def level_centered_sim() -> pd.DataFrame:
    specs, sp, _ = design()
    u_s = np.unique(np.asarray(sp.s_vals, float))
    u_r = np.unique(np.asarray(sp.r_vals, float))
    rows = []
    for ks in KAPPAS:
        for kr in KAPPAS:
            for rep in range(REPS):
                folder = RAW / f"kappa_s{ks}" / f"kappa_r{kr}" / f"rep{rep:04d}"
                if not (folder / "param_true_0.npy").exists():
                    continue
                for ch, key, uu in (("s", "A_slice", u_s), ("r", "R_slice", u_r)):
                    items = [(load_item(folder, i, specs[i], key), uu) for i in range(len(specs))]
                    d = level_centered_decomp_channel(items)
                    if d:
                        d.update(kappa_s=float(ks), kappa_r=float(kr), rep=rep, channel=ch)
                        rows.append(d)
    return pd.DataFrame(rows)


def level_centered_empirical() -> pd.DataFrame:
    import native_shim as ns
    from estimators.scrm_h.models_ar import make_scrm_h_specs

    emp = BASE / "new-results" / "Empirical_Analysis" / "output"
    rows = []
    for unit in ("Unit1", "Unit2"):
        U = ns.unit_data(BASE, unit)
        s_r = make_scrm_r_specs(U["m_d"], U["n_d"], U["states"])
        s_h = make_scrm_h_specs(U["m_d"], U["n_d"], U["states"])
        z = np.load(emp / f"nested_lrt_params_{unit}.npz", allow_pickle=True)
        for model, specs, ch, pref in (("SCRM", s_r, "s", "A"), ("SCRM", s_r, "r", "R"),
                                       ("SCRM-h", s_h, "s", "A"), ("SCRM-h", s_h, "h", "C")):
            key = {"A": "s_vals", "R": "r_vals", "C": "h_vals"}[pref]
            items = []
            for i, sp in enumerate(specs):
                y = np.asarray(z[f"{model}|rho_free|{i}"], float)[getattr(sp, pref + "_slice")]
                lv = np.unique(np.asarray(getattr(sp, key), float))
                items.append((y, lv))
            d = level_centered_decomp_channel(items)
            if d:
                d.update(unit=unit, model=model, channel=ch)
                rows.append(d)
    return pd.DataFrame(rows)


def empirical_steps() -> pd.DataFrame:
    import native_shim as ns
    from estimators.scrm_h.models_ar import make_scrm_h_specs

    emp = BASE / "new-results" / "Empirical_Analysis" / "output"
    rows = []
    for unit in ("Unit1", "Unit2"):
        U = ns.unit_data(BASE, unit)
        s_r = make_scrm_r_specs(U["m_d"], U["n_d"], U["states"])
        s_h = make_scrm_h_specs(U["m_d"], U["n_d"], U["states"])
        z = np.load(emp / f"nested_lrt_params_{unit}.npz", allow_pickle=True)
        for model, specs, ch, pref in (("SCRM", s_r, "s", "A"), ("SCRM", s_r, "r", "R"),
                                       ("SCRM-h", s_h, "s", "A"), ("SCRM-h", s_h, "h", "C")):
            fs, sr = [], []
            for i, sp in enumerate(specs):
                y = np.asarray(z[f"{model}|rho_free|{i}"], float)[getattr(sp, pref + "_slice")]
                d = np.diff(y)
                if d.sum() <= 1e-9 or d.min() <= 1e-9:
                    continue
                fs.append(d[0] / d.sum())
                sr.append(d.max() / d.min())
            if not fs:
                continue
            rows.append(dict(unit=unit, model=model, channel=ch, n=len(fs),
                             first_share_med=float(np.median(fs)),
                             first_share_min=float(np.min(fs)),
                             first_share_max=float(np.max(fs)),
                             step_ratio_med=float(np.median(sr)),
                             step_ratio_max=float(np.max(sr))))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- C
def dgp_ceiling() -> pd.DataFrame:
    """U(lo,hi) 增量下，首步占比与步长比的硬上下限（解析 + 蒙特卡洛）。"""
    lo, hi = 0.3, 1.5
    rows = []
    rng = np.random.default_rng(20261203)
    for k in (4, 5):
        n = k - 1
        fs_max = hi / (hi + (n - 1) * lo)
        fs_min = lo / (lo + (n - 1) * hi)
        sim_fs, sim_ratio = [], []
        for _ in range(400000):
            u = rng.uniform(lo, hi, n)
            sim_fs.append(u[0] / u.sum())
            sim_ratio.append(u.max() / u.min())
        sim_fs = np.array(sim_fs)
        sim_ratio = np.array(sim_ratio)
        rows.append(dict(
            K=k, n_steps=n,
            first_share_min=fs_min, first_share_max=fs_max,
            first_share_med=float(np.median(sim_fs)),
            first_share_p99=float(np.percentile(sim_fs, 99)),
            sim_first_share_max=float(sim_fs.max()),
            step_ratio_cap=hi / lo,
            step_ratio_med=float(np.median(sim_ratio)),
            step_ratio_p99=float(np.percentile(sim_ratio, 99)),
            sim_step_ratio_max=float(sim_ratio.max()),
        ))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-cell", nargs=2, default=["1", "1"])
    ap.add_argument("--dump-rep", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)

    dump = dump_raw(tuple(args.dump_cell), args.dump_rep)
    dump.to_csv(OUT / f"sim2_raw_channel_params_ks{args.dump_cell[0]}_kr{args.dump_cell[1]}_rep{args.dump_rep:04d}.csv",
                index=False)

    print(f"=== A. 4-2 原始真值，kappa=({args.dump_cell[0]},{args.dump_cell[1]}) rep{args.dump_rep:04d}，20 道题")
    print("SCRM-Linear 只能表达：s 档位 (-1.25,-0.25,+0.75,+1.75) 等步长 1.0；r 档位 (-2,-1,0,+1,+2) 等步长 1.0")
    print()
    print("s 通道 A_s（4 个档位值）与增量：")
    print(dump[["item", "A_s", "A_s_steps", "A_s_first_share", "A_s_step_ratio", "A_s_span"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print()
    print("r 通道 R_r（5 个档位值）与增量：")
    print(dump[["item", "R_r", "R_r_steps", "R_r_first_share", "R_r_step_ratio", "R_r_span"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== B. 形状 vs 斜率分解（8 个 κ 格 × 100 rep，每格 20 题）")
    dec = shape_scale_decomposition()
    dec.to_csv(OUT / "sim2_shape_scale_decomposition.csv", index=False)
    print(dec.groupby("channel")[["R2_shape_free", "R2_shared", "shape_share", "scale_share",
                                  "c_cv", "c_min", "c_max"]].median().round(4).to_string())
    print()
    print("按 κ 格（只列 s 通道，R2_shared 越低说明 SCRM-Linear 越表达不了）：")
    piv = (dec[dec.channel == "s"].groupby(["kappa_s", "kappa_r"])
           [["R2_shape_free", "R2_shared", "shape_share", "scale_share"]].median().round(4))
    print(piv.to_string())

    print("\n=== C. U(0.3,1.5) 的硬上限")
    ceil = dgp_ceiling()
    ceil.to_csv(OUT / "sim2_dgp_increment_ceiling.csv", index=False)
    print(ceil.round(4).to_string(index=False))

    print("\n=== D. 档位层面（剔除 sum-zero 记账项）的形状 vs 斜率分解：仿真")
    cen = level_centered_sim()
    cen.to_csv(OUT / "sim2_shape_scale_centered.csv", index=False)
    print(cen.groupby("channel")[["R2_shape_free", "R2_shared", "shape_share", "scale_share",
                                  "c_cv", "c_min", "c_max"]].median().round(4).to_string())

    print("\n=== E. 同一分解用在实证拟合曲线上")
    ecen = level_centered_empirical()
    ecen.to_csv(OUT / "empirical_shape_scale_centered.csv", index=False)
    print(ecen.set_index(["unit", "model", "channel"])
          [["R2_shape_free", "R2_shared", "shape_share", "scale_share", "c_cv"]]
          .round(4).to_string())

    print("\n=== F. 实证逐题步长比与首步占比（对照 Linear 锁死的 1/K 与 1.0）")
    esteps = empirical_steps()
    esteps.to_csv(OUT / "empirical_channel_steps.csv", index=False)
    print(esteps.round(3).to_string(index=False))

    print(f"\n已写：{OUT}")


if __name__ == "__main__":
    main()
