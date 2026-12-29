"""Re-run every aggregate analysis on the merged 4x4 (16-cell) Sim2 data set.

Input : merged_4x4/tables/sim2_all_fits.csv   (44800 rows, 6400 datasets)
Output: merged_4x4/tables/*.csv               (11 analysis tables)

The definitions are deliberately the same ones used in the 9-cell review
(same converged filter, same BIC-win set, same diag/cross reading), so the
numbers are comparable cell by cell with the earlier batch.  What changes is
coverage: all 16 lattice points of kappa_s x kappa_r now exist, so the
convergence / recovery picture is complete instead of having holes.
"""
from __future__ import annotations

import collections
import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
MERGED = ROOT / "merged_4x4"
TAB = MERGED / "tables"
OLD = ROOT.parents[1] / "results" / "ana" / "sim2" / "tables"

MODELS = ["SCRM", "SCRM-h", "SCRM-Linear", "2D-NRM(unr)", "NRM", "DI-2PL", "TF-GPCM"]
MODELS_2D = ["SCRM", "SCRM-h", "SCRM-Linear", "2D-NRM(unr)"]
SAME_SPACE = ["SCRM", "SCRM-h", "SCRM-Linear", "2D-NRM(unr)", "NRM"]
NMS = ["4-2", "4-3", "5-3", "6-2"]
KS = [0.01, 0.5, 1.0, 3.0]
KR = [0.01, 0.5, 1.0, 3.0]
CELLS = [(ks, kr) for ks in KS for kr in KR]
LAB = lambda ks, kr: f"{ks:g}-{kr:g}"

AGG = ["neg2LL", "AIC", "BIC", "CAIC", "rho", "q", "n_iter",
       "rmse_phi", "rmse_theta", "rmse_phi_signaligned", "rmse_theta_signaligned",
       "abs_phi_phi_true", "abs_phi_theta_true", "abs_theta_theta_true", "abs_theta_phi_true",
       "phi_s_partial", "theta_r_partial", "phi_r_partial", "theta_s_partial",
       "uni_r_phi", "uni_r_theta", "abs_uni_r_phi", "abs_uni_r_theta",
       "corr_s_obs", "corr_r_obs", "rmse_A_s", "rel_rmse_A_s", "corr_A_s",
       "n_items_used", "runtime_sec"]


def load():
    f = pd.read_csv(TAB / "sim2_all_fits.csv", low_memory=False)
    for c in ["converged", "ok"]:
        f[c] = f[c].astype(str).str.lower().isin(["true", "1", "1.0"])
    for c in AGG + ["kappa_s", "kappa_r", "rep"]:
        f[c] = pd.to_numeric(f[c], errors="coerce")
    f["kappa_s"] = f["kappa_s"].round(3)
    f["kappa_r"] = f["kappa_r"].round(3)
    f["cell"] = [LAB(a, b) for a, b in zip(f["kappa_s"], f["kappa_r"])]
    return f


def main() -> None:
    f = load()
    good = f[f["ok"]].copy()

    # ---------------------------------------------------------------- 1 aggregate
    conv = good[good["converged"]]
    g = conv.groupby(["nm", "kappa_s", "kappa_r", "model"], as_index=False)
    agg = g[AGG].mean()
    agg["n"] = g.size()["size"].values
    nfit = good.groupby(["nm", "kappa_s", "kappa_r", "model"]).size().rename("n_fit")
    agg = agg.merge(nfit, on=["nm", "kappa_s", "kappa_r", "model"], how="left")
    agg["conv_rate"] = agg["n"] / agg["n_fit"]
    agg = agg.sort_values(["nm", "kappa_s", "kappa_r", "model"]).reset_index(drop=True)
    agg.to_csv(TAB / "sim2_by_cell_model.csv", index=False)
    print(f"1 sim2_by_cell_model.csv            {len(agg)} 行 (应为 {4*16*7})")

    # ---------------------------------------------------------------- 2 convergence
    conv_rows = []
    for nm in NMS:
        for ks, kr in CELLS:
            for m in MODELS:
                d = good[(good["nm"] == nm) & (good["kappa_s"] == ks)
                         & (good["kappa_r"] == kr) & (good["model"] == m)]
                nc = int(d["converged"].sum())
                conv_rows.append({
                    "nm": nm, "kappa_s": ks, "kappa_r": kr, "cell": LAB(ks, kr),
                    "model": m, "n_fit": len(d), "n_converged": nc,
                    "conv_rate": nc / len(d) if len(d) else np.nan,
                    "median_n_iter": float(d.loc[d["converged"], "n_iter"].median())
                    if nc else np.nan,
                    "stop_reason_mode": d.loc[d["converged"], "stop_reason"].mode().iat[0]
                    if nc and len(d.loc[d["converged"], "stop_reason"].mode()) else "",
                })
    cvg = pd.DataFrame(conv_rows)
    cvg.to_csv(TAB / "sim2_convergence.csv", index=False)
    print(f"2 sim2_convergence.csv              {len(cvg)} 行")

    # conv rate flattened to one row per (structure, cell)
    piv = cvg.pivot_table(index=["nm", "kappa_s", "kappa_r"], columns="model",
                          values="conv_rate")
    cellconv = piv.reset_index()
    cellconv["cell"] = [LAB(a, b) for a, b in zip(cellconv["kappa_s"], cellconv["kappa_r"])]
    cellconv.to_csv(TAB / "new_convergence_by_cell.csv", index=False)

    cellconv_mean = (cvg.groupby("cell", as_index=False)
                        .agg(conv_rate_mean=("conv_rate", "mean"),
                             conv_rate_min=("conv_rate", "min"))
                        .assign(kappa_s=lambda d: d["cell"].str.split("-").str[0].astype(float),
                                kappa_r=lambda d: d["cell"].str.split("-").str[1].astype(float)))
    cellconv_mean.to_csv(TAB / "convergence_grid.csv", index=False)
    print(f"  convergence_grid.csv              {len(cellconv_mean)} 行 (16 格)")

    # ---------------------------------------------------------------- 3 BIC ranks
    rank_rows = []
    for nm in NMS:
        for ks, kr in CELLS:
            sub = agg[(agg["nm"] == nm) & (agg["kappa_s"] == ks) & (agg["kappa_r"] == kr)]
            if sub.empty:
                continue
            for metric in ("BIC", "CAIC", "neg2LL"):
                s = sub.sort_values(metric)
                best = s.iloc[0][metric]
                for i, (_, r) in enumerate(s.iterrows(), start=1):
                    rank_rows.append({
                        "nm": nm, "kappa_s": ks, "kappa_r": kr, "cell": LAB(ks, kr),
                        "model": r["model"], "criterion": metric,
                        "value": r[metric], "delta": r[metric] - best, "rank": i,
                        "best": r["model"] == s.iloc[0]["model"],
                    })
    rank = pd.DataFrame(rank_rows)
    rank.to_csv(TAB / "sim2_model_rank_by_cell.csv", index=False)
    print(f"3 sim2_model_rank_by_cell.csv       {len(rank)} 行")

    # ---------------------------------------------------------------- 4 wide cell
    wide_cols = ["neg2LL", "BIC", "CAIC", "rho", "q", "rmse_phi_signaligned",
                 "rmse_theta_signaligned", "phi_s_partial", "theta_r_partial",
                 "uni_r_phi", "uni_r_theta", "corr_s_obs", "corr_r_obs",
                 "rmse_A_s", "n_items_used"]
    w = agg.pivot_table(index=["nm", "kappa_s", "kappa_r"], columns="model",
                        values=wide_cols)
    w.columns = [f"{m}|{c}" for c, m in w.columns]
    w = w.reset_index().sort_values(["nm", "kappa_s", "kappa_r"])
    w.to_csv(TAB / "sim2_wide_cell.csv", index=False)
    print(f"4 sim2_wide_cell.csv                {len(w)} 行 x {w.shape[1]} 列")

    # ---------------------------------------------------------------- 5 separation
    sep_rows = []
    for ks, kr in CELLS:
        row = {"cell": LAB(ks, kr), "kappa_s": ks, "kappa_r": kr}
        for m in MODELS_2D:
            s = agg[(agg["model"] == m) & (agg["kappa_s"] == ks) & (agg["kappa_r"] == kr)]
            if s.empty:
                continue
            s = s.iloc[0]
            row.update({
                f"{m}_diag_phi": s["abs_phi_phi_true"], f"{m}_cross_phi": s["abs_phi_theta_true"],
                f"{m}_diag_theta": s["abs_theta_theta_true"], f"{m}_cross_theta": s["abs_theta_phi_true"],
                f"{m}_phi_s_partial": s["phi_s_partial"], f"{m}_theta_r_partial": s["theta_r_partial"],
            })
        sep_rows.append(row)
    sep = pd.DataFrame(sep_rows)
    sep.to_csv(TAB / "separation_by_cell.csv", index=False)
    print(f"5 separation_by_cell.csv            {len(sep)} 行")

    # ---------------------------------------------------------------- 6 BIC wins
    idx = {(r.nm, r.kappa_s, r.kappa_r, int(r.rep), r.model): r
           for r in f[f["ok"]].itertuples()}
    win_rows = []
    tot = collections.Counter()
    totn = 0
    for ks, kr in CELLS:
        win = collections.Counter()
        n = 0
        for nm in NMS:
            for rep in range(100):
                rs = [idx.get((nm, ks, kr, rep, m)) for m in SAME_SPACE]
                if any(r is None or not r.converged for r in rs):
                    continue
                n += 1
                win[min(rs, key=lambda r: r.BIC).model] += 1
        tot.update(win); totn += n
        win_rows.append({"cell": LAB(ks, kr), "n_comparable": n,
                         **{m: win[m] for m in SAME_SPACE}})
    win_rows.append({"cell": "all", "n_comparable": totn,
                     **{m: tot[m] for m in SAME_SPACE}})
    pd.DataFrame(win_rows).to_csv(TAB / "bic_win_same_space.csv", index=False)
    print(f"6 bic_win_same_space.csv            {len(win_rows)} 行（末行 all，n={totn}）")

    # ---------------------------------------------------------------- 7 pairwise
    pr = []
    for a, b in [("SCRM", "SCRM-h"), ("SCRM", "SCRM-Linear")]:
        tot = collections.Counter(); totn = 0
        for ks, kr in CELLS:
            n = 0; win = collections.Counter()
            for nm in NMS:
                for rep in range(100):
                    x = idx.get((nm, ks, kr, rep, a)); y = idx.get((nm, ks, kr, rep, b))
                    if x is None or y is None or not x.converged or not y.converged:
                        continue
                    n += 1
                    for k in ("neg2LL", "AIC", "BIC", "CAIC"):
                        if float(getattr(x, k)) < float(getattr(y, k)):
                            win[k] += 1
            tot.update(win); totn += n
            pr.append({"pair": f"{a} vs {b}", "cell": LAB(ks, kr), "n_comparable": n,
                       **{f"win_{k}": win[k] for k in ("neg2LL", "AIC", "BIC", "CAIC")}})
        pr.append({"pair": f"{a} vs {b}", "cell": "all", "n_comparable": totn,
                   **{f"win_{k}": tot[k] for k in ("neg2LL", "AIC", "BIC", "CAIC")}})
    pd.DataFrame(pr).to_csv(TAB / "pairwise_counts.csv", index=False)
    print(f"7 pairwise_counts.csv               {len(pr)} 行")

    # ---------------------------------------------------------------- 8 dim lines
    per_rep = (good[good["converged"]].assign(
        val_phi=lambda d: np.where(d["model"].isin(MODELS_2D), d["abs_phi_phi_true"], d["abs_uni_r_phi"]),
        val_theta=lambda d: np.where(d["model"].isin(MODELS_2D), d["abs_theta_theta_true"], d["abs_uni_r_theta"]),
    ).groupby(["nm", "kappa_s", "kappa_r", "model", "rep"], as_index=False)[["val_phi", "val_theta"]].mean())
    dl = per_rep.groupby(["kappa_s", "kappa_r", "model"], as_index=False).agg(
        phi_mean=("val_phi", "mean"), phi_sd=("val_phi", "std"),
        theta_mean=("val_theta", "mean"), theta_sd=("val_theta", "std"),
        n_rep=("val_phi", "size"))
    dl.to_csv(TAB / "dim_lines_2026.csv", index=False)
    print(f"8 dim_lines_2026.csv                {len(dl)} 行 (应为 {16*7})")

    # ---------------------------------------------------------------- 9 old vs new
    oldrows = []
    oldpath = OLD / "dimensional_interpretation_data.csv"
    if oldpath.exists():
        old = pd.read_csv(oldpath, low_memory=False)
        om = (old.groupby(["delta_s", "delta_r", "model_label", "metric"], as_index=False)
                 ["value"].mean())
        om["k"] = list(zip(om["delta_s"].round(3), om["delta_r"].round(3),
                           om["model_label"], om["metric"]))
        omap = {k: v for k, v in zip(om["k"], om["value"])}
        pairs = [("SCRM", "SCRM", [("abs_phi_phi_true", "phi_phi"), ("abs_phi_theta_true", "phi_theta"),
                                   ("abs_theta_theta_true", "theta_theta"), ("abs_theta_phi_true", "theta_phi")]),
                 ("SCRM-h", "SCRM-h", [("abs_phi_phi_true", "phi_phi"), ("abs_phi_theta_true", "phi_theta"),
                                       ("abs_theta_theta_true", "theta_theta"), ("abs_theta_phi_true", "theta_phi")]),
                 ("NRM", "NRM", [("abs_uni_r_phi", "vartheta_phi"), ("abs_uni_r_theta", "vartheta_theta")]),
                 ("DI-2PL", "DI-2PL", [("abs_uni_r_phi", "vartheta_phi"), ("abs_uni_r_theta", "vartheta_theta")]),
                 ("TF-GPCM", "TF-GPCM", [("abs_uni_r_phi", "vartheta_phi"), ("abs_uni_r_theta", "vartheta_theta")])]
        for mnew, mold, metrics in pairs:
            for ks, kr in CELLS:
                for mn, mo in metrics:
                    s = agg[(agg["model"] == mnew) & (agg["kappa_s"] == ks) & (agg["kappa_r"] == kr)]
                    if s.empty:
                        continue
                    nv = float(s.iloc[0][mn])
                    ov = omap.get((round(ks, 3), round(kr, 3), mold, mo))
                    oldrows.append({
                        "model": mnew, "cell": LAB(ks, kr), "metric_new": mn,
                        "abs_value_new": nv,
                        "metric_old": mo if ov is not None else "",
                        "abs_value_old": ov if ov is not None else np.nan,
                        "delta": (nv - ov) if ov is not None else np.nan,
                        "has_old": ov is not None,
                    })
        ovn = pd.DataFrame(oldrows)
        ovn.to_csv(TAB / "dim_interpretation_old_vs_new.csv", index=False)
        both = ovn.dropna(subset=["abs_value_old"])
        print(f"9 dim_interpretation_old_vs_new.csv {len(ovn)} 行，其中 {len(both)} 行可与旧论文格对上；"
              f"对上部分 |差| 中位 {both['delta'].abs().median():.4f} 最大 {both['delta'].abs().max():.4f}")
    else:
        print(f"9 旧论文表缺失（{oldpath}），跳过新旧对照")

    # ---------------------------------------------------------------- 10 grid map
    grid_rows = []
    for ks, kr in CELLS:
        row = {"cell": LAB(ks, kr), "kappa_s": ks, "kappa_r": kr}
        for m in MODELS_2D:
            s = agg[(agg["model"] == m) & (agg["kappa_s"] == ks) & (agg["kappa_r"] == kr)]
            if s.empty:
                continue
            s = s.iloc[0]
            row[f"{m}|phi"] = s["abs_phi_phi_true"]
            row[f"{m}|theta"] = s["abs_theta_theta_true"]
        for m in ["NRM", "DI-2PL", "TF-GPCM"]:
            s = agg[(agg["model"] == m) & (agg["kappa_s"] == ks) & (agg["kappa_r"] == kr)]
            if s.empty:
                continue
            row[f"{m}|phi"] = s["abs_uni_r_phi"]
            row[f"{m}|theta"] = s["abs_uni_r_theta"]
        grid_rows.append(row)
    pd.DataFrame(grid_rows).to_csv(TAB / "recovery_grid.csv", index=False)
    print(f"10 recovery_grid.csv               {len(grid_rows)} 行")

    # ---------------------------------------------------------------- 11 headline
    def m_of(model, metric, cell=None):
        d = agg[agg["model"] == model]
        if cell:
            d = d[d["cell"] == cell]
        return float(d[metric].mean())

    hl = {
        "n_datasets": int(f[["nm", "kappa_s", "kappa_r", "rep"]].drop_duplicates().shape[0]),
        "n_fit_records": int(len(f)),
        "overall_conv_rate": float(f["converged"].mean()),
        "conv_rate_by_run": {k: float(v) for k, v in
                             f.groupby("source_run")["converged"].mean().items()},
        "conv_rate_worst_model": float(cvg.groupby("model")["conv_rate"].mean().min()),
        "conv_rate_by_model": {k: float(v) for k, v in
                               cvg.groupby("model")["conv_rate"].mean().items()},
        "conv_rate_by_cell_min": float(cellconv_mean["conv_rate_mean"].min()),
        "cell_with_worst_conv": str(cellconv_mean.sort_values("conv_rate_mean").iloc[0]["cell"]),
        "BIC_win_all": {r["cell"]: None for r in []} or
                       pd.read_csv(TAB / "bic_win_same_space.csv").iloc[-1].drop("cell").to_dict(),
    }
    (MERGED / "HEADLINE.json").write_text(json.dumps(hl, indent=2, ensure_ascii=False, default=float))
    print("11 HEADLINE.json 已写")
    print(json.dumps(hl, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
