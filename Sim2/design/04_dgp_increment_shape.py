#!/usr/bin/env python
"""DGP 通道增量形状诊断：现在的仿真，题目参数到底是"线性递增"还是"非线性"。

只读已有产物，不重跑仿真、不重跑拟合：
  - 真值曲线：results/raw/S5/raw/4-2/kappa_s*/kappa_r*/rep*/param_true_{i}.npy
  - 实证曲线：new-results/Empirical_Analysis/output/nested_lrt_params_{unit}.npz

四个指标（每题每通道各算一次）：
  1. lin_R2        把 K 个档位的水平值对档位序号做最小二乘直线拟合的 R^2
  2. chord_dev     去掉直线趋势后，残差最大绝对值 / 该曲线自己跨度
  3. incr_cv       相邻增量 d_j 的变异系数 sd(d)/mean(d)
  4. first_share   首步增量占总增量之比 d_0 / sum(d)

另算两个"跨题"指标（同一份数据里 20 道题之间）：
  5. slope_cv      每步斜率的跨题变异系数
  6. first_is_max  首增量是否为该题最大增量的比例（纯线性随机 DGP 下应为 1/(K-1)）

用法：python3 04_dgp_increment_shape.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(".")
SIM = BASE / "new-results" / "Simulation_2_Channel_Strength"
OUT = SIM / "output"
RAW = BASE / "results" / "raw" / "S5" / "raw" / "4-2"
EMP = BASE / "new-results" / "Empirical_Analysis" / "output"

sys.path.insert(0, str(BASE / "results" / "package" / "fitting_package"))
sys.path.insert(0, str(BASE / "new-results" / "scrm_pkg"))
sys.path.insert(0, str(BASE / "new-results" / "Empirical_Analysis" / "code"))

from config import homogeneous_design  # noqa: E402
from estimators.scrm_r.models_ar import make_scrm_r_specs  # noqa: E402
from estimators.scrm_h.models_ar import make_scrm_h_specs  # noqa: E402

KAPPAS = ("0.01", "0.5", "1")
REPS = 100


# ----------------------------------------------------------------------------- 指标
def curve_metrics(y: np.ndarray) -> dict:
    y = np.asarray(y, dtype=np.float64)
    x = np.arange(y.size, dtype=np.float64)
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    fit = A @ coef
    ss_res = float(((y - fit) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    span = float(y.max() - y.min())
    d = np.diff(y)
    dd = np.diff(d)
    if np.all(dd >= -1e-9):
        shape = "convex"      # 增量越走越大（先缓后陡）
    elif np.all(dd <= 1e-9):
        shape = "concave"     # 增量越走越小（先陡后缓）
    else:
        shape = "mixed"
    return dict(
        k=int(y.size),
        lin_R2=1.0 - ss_res / ss_tot if ss_tot > 1e-12 else np.nan,
        chord_dev=float(np.abs(y - fit).max() / span) if span > 1e-9 else np.nan,
        incr_cv=float(d.std() / d.mean()) if d.mean() > 1e-9 else np.nan,
        first_share=float(d[0] / d.sum()) if d.sum() > 1e-9 else np.nan,
        first_is_max=int(np.argmax(d) == 0),
        slope=float(span / (y.size - 1)),
        shape=shape,
    )


# ----------------------------------------------------------------------------- 真值
def collect_truth() -> tuple[pd.DataFrame, pd.DataFrame]:
    m_d, n_d, states = homogeneous_design(20, 2, 4)
    specs = make_scrm_r_specs(m_d, n_d, states)
    per_item, per_set = [], []
    for ks in KAPPAS:
        for kr in KAPPAS:
            for rep in range(REPS):
                folder = RAW / f"kappa_s{ks}" / f"kappa_r{kr}" / f"rep{rep:04d}"
                if not (folder / "param_true_0.npy").exists():
                    continue
                for ch, key in (("s", "A_slice"), ("r", "R_slice")):
                    curves = []
                    for i, sp in enumerate(specs):
                        y = np.load(folder / f"param_true_{i}.npy")[getattr(sp, key)]
                        if y.size < 2 or y.max() - y.min() < 1e-9:
                            continue
                        m = curve_metrics(y)
                        m.update(kappa_s=float(ks), kappa_r=float(kr), rep=rep,
                                 item=i, channel=ch, source="dgp_truth")
                        per_item.append(m)
                        curves.append(y)
                    if len(curves) >= 5:
                        sl = np.array([(y.max() - y.min()) / (y.size - 1) for y in curves])
                        fs = np.array([np.diff(y)[0] / np.diff(y).sum() for y in curves])
                        per_set.append(dict(
                            kappa_s=float(ks), kappa_r=float(kr), rep=rep, channel=ch,
                            n_items=len(curves),
                            slope_cv=float(sl.std() / sl.mean()),
                            slope_ratio=float(sl.max() / sl.min()),
                            first_share_cv=float(fs.std() / fs.mean()),
                            first_share_min=float(fs.min()),
                            first_share_max=float(fs.max()),
                            first_is_max_frac=float(np.mean([np.argmax(np.diff(y)) == 0 for y in curves])),
                        ))
    return pd.DataFrame(per_item), pd.DataFrame(per_set)


# ----------------------------------------------------------------------------- 实证
def collect_empirical() -> tuple[pd.DataFrame, pd.DataFrame]:
    import native_shim as ns

    per_item, per_set = [], []
    for unit in ("Unit1", "Unit2"):
        U = ns.unit_data(BASE, unit)
        sp_r = make_scrm_r_specs(U["m_d"], U["n_d"], U["states"])
        sp_h = make_scrm_h_specs(U["m_d"], U["n_d"], U["states"])
        z = np.load(EMP / f"nested_lrt_params_{unit}.npz", allow_pickle=True)
        for model, specs, ch, pref in (("SCRM", sp_r, "s", "A"), ("SCRM", sp_r, "r", "R"),
                                       ("SCRM-h", sp_h, "s", "A"), ("SCRM-h", sp_h, "h", "C")):
            curves = []
            for i, sp in enumerate(specs):
                y = np.asarray(z[f"{model}|rho_free|{i}"], dtype=np.float64)[getattr(sp, pref + "_slice")]
                if y.size < 2 or y.max() - y.min() < 1e-9:
                    continue
                m = curve_metrics(y)
                m.update(unit=unit, model=model, channel=ch, item=i, source="empirical")
                per_item.append(m)
                curves.append(y)
            sl = np.array([(y.max() - y.min()) / (y.size - 1) for y in curves])
            fs = np.array([np.diff(y)[0] / np.diff(y).sum() for y in curves])
            per_set.append(dict(
                unit=unit, model=model, channel=ch, n_items=len(curves),
                slope_cv=float(sl.std() / sl.mean()), slope_ratio=float(sl.max() / sl.min()),
                first_share_cv=float(fs.std() / fs.mean()),
                first_share_min=float(fs.min()), first_share_max=float(fs.max()),
                first_is_max_frac=float(np.mean([np.argmax(np.diff(y)) == 0 for y in curves])),
            ))
    return pd.DataFrame(per_item), pd.DataFrame(per_set)


# ----------------------------------------------------------------------------- 校准
def geometric_calibration() -> pd.DataFrame:
    """几何衰减形状 omega^j 作为确定性参照，用来给实测 R^2 / 偏离量定标。"""
    rows = []
    for k in (4, 5):
        for w in (1.0, 0.85, 0.7, 0.56, 0.45, 0.35, 0.25, 0.18, 0.13, 0.09):
            share = np.array([w ** j for j in range(k - 1)], dtype=np.float64)
            share /= share.sum()
            y = np.concatenate([[0.0], np.cumsum(share)])
            m = curve_metrics(y)
            m.update(omega=w, k=k, source="geometric_reference")
            rows.append(m)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    item_t, set_t = collect_truth()
    item_e, set_e = collect_empirical()
    cal = geometric_calibration()

    item_t.to_csv(OUT / "dgp_increment_shape_items.csv", index=False)
    set_t.to_csv(OUT / "dgp_increment_shape_sets.csv", index=False)
    item_e.to_csv(OUT / "empirical_increment_shape_items.csv", index=False)
    set_e.to_csv(OUT / "empirical_increment_shape_sets.csv", index=False)
    cal.to_csv(OUT / "geometric_shape_reference.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"真值曲线 {len(item_t)} 条；实证曲线 {len(item_e)} 条\n")

    print("=== DGP 真值（分档数）")
    print(item_t.groupby("k")[["lin_R2", "chord_dev", "incr_cv", "first_share"]]
          .median().round(4).to_string())
    print("\n分位数：")
    print(item_t[["lin_R2", "chord_dev", "incr_cv", "first_share"]]
          .quantile([.05, .25, .5, .75, .95]).round(4).to_string())
    print("\n形状分类（%）：")
    print(item_t.groupby(["k", "shape"]).size().unstack(fill_value=0)
          .pipe(lambda d: (d.T / d.sum(axis=1)).T * 100).round(1).to_string())

    print("\n=== DGP 跨题（同一数据集内 20 题之间）")
    print(set_t.groupby("channel")[["slope_cv", "slope_ratio", "first_share_cv",
                                    "first_is_max_frac"]].median().round(3).to_string())

    print("\n=== 实证")
    print(item_e.groupby(["unit", "model", "channel"])[["lin_R2", "chord_dev", "incr_cv", "first_share"]]
          .median().round(3).to_string())
    print("\n=== 实证跨题")
    print(set_e.set_index(["unit", "model", "channel"])[["slope_cv", "slope_ratio",
                                                         "first_share_cv", "first_is_max_frac"]]
          .round(3).to_string())

    print("\n=== 几何衰减参照（K=5）")
    print(cal[cal.k == 5][["omega", "first_share", "lin_R2", "chord_dev", "incr_cv"]]
          .round(3).to_string(index=False))

    print(f"\n已写：{OUT}")


if __name__ == "__main__":
    main()
