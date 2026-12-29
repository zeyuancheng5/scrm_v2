"""S6 summaries: nested LRT, ρ / item / latent recovery by nm."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from paths import OUT_SIM, ensure_out_dirs, ensure_repo_on_path

ensure_repo_on_path()

from sim.common.fit_convergence import (  # noqa: E402
    load_s6_convergence_by_rep,
    print_convergence_summary,
    summarize_s6_convergence_by_cell,
)

OUT = OUT_SIM / "S6"
RAW = OUT / "raw"

FIT_METRIC_COLS = [
    "rho_hat",
    "rho_bias",
    "r_g",
    "r_t",
    "r_g0",
    "A_bias",
    "A_rmse",
    "A_r",
    "R_bias",
    "R_rmse",
    "R_r",
    "b_bias",
    "b_rmse",
    "b_r",
    "LogLik",
    "neg2LL",
    "AIC",
    "BIC",
    "param_count",
    "converged",
    "n_iter",
    "stop_reason",
    "fit_valid",
    "m1_fit_valid",
    "m1_attempts",
    "m1_n_converged",
    "m1_n_nested_ok",
    "sec",
]

NESTED_COLS = [
    "nested_lrt_valid",
    "m1_fit_valid",
    "m1_attempts",
    "delta_ll",
    "delta_neg2ll",
    "lrt_df",
    "chi2_p",
    "reject_05",
    "delta_bic",
    "delta_aic",
    "prefer_M1_bic",
    "prefer_M1_aic",
    "correct_select_lrt",
    "correct_select_bic",
]

LATENT_ABS_COLS = [
    "bias_g",
    "bias_t",
    "mae_g",
    "mae_t",
    "rmse_g",
    "rmse_t",
    "zrmse_g",
    "zrmse_t",
    "r_g",
    "r_t",
]


def _mc_se(s: pd.Series) -> float:
    s = s.dropna()
    if len(s) <= 1:
        return float("nan")
    return float(s.std(ddof=1) / np.sqrt(len(s)))


def _mean_se(g: pd.DataFrame, col: str) -> pd.Series:
    return g[col].apply(lambda x: pd.Series({"mean": x.mean(), "mc_se": _mc_se(x)}))


def _load_fit_rows(raw_root: Path) -> pd.DataFrame:
    rows = []
    for rep_mp in sorted(raw_root.glob("*/*/rep*/meta.json")):
        rep_meta = json.loads(rep_mp.read_text(encoding="utf-8"))
        if rep_meta.get("level") != "rep" or not rep_meta.get("ok"):
            continue
        if int(rep_meta.get("rep_complete", rep_meta.get("ok", 0))) != 1:
            continue
        if int(rep_meta.get("nested_lrt_valid", 0)) != 1:
            continue
        rep_dir = rep_mp.parent
        base = {k: rep_meta[k] for k in rep_meta if k not in ("error",)}
        for setting in ("M0", "M1"):
            fmp = rep_dir / f"fit_{setting}" / "meta.json"
            if not fmp.exists():
                continue
            fmeta = json.loads(fmp.read_text(encoding="utf-8"))
            row = {
                "nm": base.get("nm"),
                "n": base.get("n"),
                "m": base.get("m"),
                "key_ratio": base.get("key_ratio"),
                "abs_2m_n": base.get("abs_2m_n"),
                "rho_true": base.get("rho_true"),
                "rep": base.get("rep"),
                "fit_setting": setting,
                "empty_rate": base.get("empty_rate"),
            }
            for c in FIT_METRIC_COLS + ["converged", "n_iter", "stop_reason", "fit_valid", "m1_fit_valid"]:
                if c in fmeta:
                    row[c] = fmeta[c]
            rows.append(row)
    return pd.DataFrame(rows)


def _latent_abs_metrics(
    gamma_hat: np.ndarray,
    theta_hat: np.ndarray,
    gamma_true: np.ndarray,
    theta_true: np.ndarray,
) -> dict[str, float]:
    """Person-level absolute recovery vs true γ, θ (hats already sign-aligned)."""
    g_hat = np.asarray(gamma_hat, dtype=np.float64).ravel()
    t_hat = np.asarray(theta_hat, dtype=np.float64).ravel()
    g_true = np.asarray(gamma_true, dtype=np.float64).ravel()
    t_true = np.asarray(theta_true, dtype=np.float64).ravel()
    dg = g_hat - g_true
    dt = t_hat - t_true
    sg = float(g_true.std())
    st = float(t_true.std())
    return {
        "bias_g": float(dg.mean()),
        "bias_t": float(dt.mean()),
        "mae_g": float(np.abs(dg).mean()),
        "mae_t": float(np.abs(dt).mean()),
        "rmse_g": float(np.sqrt(np.mean(dg**2))),
        "rmse_t": float(np.sqrt(np.mean(dt**2))),
        "zrmse_g": float(np.sqrt(np.mean(dg**2)) / sg) if sg > 1e-12 else float("nan"),
        "zrmse_t": float(np.sqrt(np.mean(dt**2)) / st) if st > 1e-12 else float("nan"),
        "r_g": float(np.corrcoef(g_hat, g_true)[0, 1]),
        "r_t": float(np.corrcoef(t_hat, t_true)[0, 1]),
    }


def _load_latent_abs_rows(raw_root: Path) -> pd.DataFrame:
    rows = []
    for rep_mp in sorted(raw_root.glob("*/*/rep*/meta.json")):
        rep_meta = json.loads(rep_mp.read_text(encoding="utf-8"))
        if rep_meta.get("level") != "rep" or not rep_meta.get("ok"):
            continue
        if int(rep_meta.get("rep_complete", rep_meta.get("ok", 0))) != 1:
            continue
        if int(rep_meta.get("nested_lrt_valid", 0)) != 1:
            continue
        rep_dir = rep_mp.parent
        gamma_true = np.load(rep_dir / "gamma_true.npy")
        theta_true = np.load(rep_dir / "theta_true.npy")
        base = {
            "nm": rep_meta.get("nm"),
            "n": rep_meta.get("n"),
            "m": rep_meta.get("m"),
            "key_ratio": rep_meta.get("key_ratio"),
            "abs_2m_n": rep_meta.get("abs_2m_n"),
            "rho_true": rep_meta.get("rho_true"),
            "rep": rep_meta.get("rep"),
            "empty_rate": rep_meta.get("empty_rate"),
        }
        for setting in ("M0", "M1"):
            fit_dir = rep_dir / f"fit_{setting}"
            if not (fit_dir / "gamma_hat.npy").exists():
                continue
            met = _latent_abs_metrics(
                np.load(fit_dir / "gamma_hat.npy"),
                np.load(fit_dir / "theta_hat.npy"),
                gamma_true,
                theta_true,
            )
            rows.append({**base, "fit_setting": setting, **met})
    return pd.DataFrame(rows)


def _paired_m0_m1_delta(latent_df: pd.DataFrame) -> pd.DataFrame:
    """Wide paired contrasts (M0 − M1) on absolute latent metrics."""
    m0 = latent_df[latent_df.fit_setting == "M0"].set_index(["nm", "rho_true", "rep"])
    m1 = latent_df[latent_df.fit_setting == "M1"].set_index(["nm", "rho_true", "rep"])
    idx = m0.index.intersection(m1.index)
    if len(idx) == 0:
        return pd.DataFrame()
    rows = []
    for keys, _ in idx.to_frame(index=False).groupby(["nm", "rho_true"], sort=True):
        nm, rho_true = keys
        sub_idx = idx[idx.get_level_values("nm") == nm]
        sub_idx = sub_idx[sub_idx.get_level_values("rho_true") == rho_true]
        rec = {"nm": nm, "rho_true": rho_true, "n_rep": len(sub_idx)}
        for c in LATENT_ABS_COLS:
            d = m0.loc[sub_idx, c] - m1.loc[sub_idx, c]
            rec[f"delta_{c}_mean"] = float(d.mean())
            rec[f"delta_{c}_mc_se"] = _mc_se(d)
            if c.startswith(("mae_", "rmse_", "zrmse_")):
                rec[f"M0_worse_{c}_rate"] = float((d > 0).mean())
        rows.append(rec)
    out = pd.DataFrame(rows)
    if "key_ratio" not in out.columns and len(out):
        kr = latent_df.groupby("nm", as_index=False)["key_ratio"].first()
        out = out.merge(kr, on="nm", how="left")
        out = out.sort_values(["rho_true", "key_ratio", "nm"])
    return out


def _load_nested(raw_root: Path) -> pd.DataFrame:
    rows = []
    for rep_mp in sorted(raw_root.glob("*/*/rep*/meta.json")):
        rep_meta = json.loads(rep_mp.read_text(encoding="utf-8"))
        if rep_meta.get("level") != "rep" or not rep_meta.get("ok"):
            continue
        if int(rep_meta.get("rep_complete", rep_meta.get("ok", 0))) != 1:
            continue
        if int(rep_meta.get("nested_lrt_valid", 0)) != 1:
            continue
        row = {k: rep_meta.get(k) for k in (
            "nm", "n", "m", "key_ratio", "abs_2m_n", "rho_true", "rep", "empty_rate",
            "M0_r_g", "M0_r_t", "M1_r_g", "M1_r_t", "M1_rho_hat", "M1_rho_bias",
            "M1_m1_fit_valid", "M1_attempts",
            *NESTED_COLS,
        )}
        rows.append(row)
    return pd.DataFrame(rows)


def _summarize_by_nm(df: pd.DataFrame, group_cols: list[str], value_cols: list[str]) -> pd.DataFrame:
    parts = []
    for keys, g in df.groupby(group_cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(group_cols, keys))
        rec["n_rep"] = len(g)
        for c in value_cols:
            if c not in g.columns:
                continue
            if not pd.api.types.is_numeric_dtype(g[c]):
                continue
            rec[f"{c}_mean"] = float(g[c].mean())
            rec[f"{c}_mc_se"] = _mc_se(g[c])
        parts.append(rec)
    out = pd.DataFrame(parts)
    if "key_ratio" in out.columns:
        out = out.sort_values(["rho_true", "key_ratio", "nm"])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="S6 analysis tables")
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    ensure_out_dirs()
    raw = Path(args.raw)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    conv_all = load_s6_convergence_by_rep(raw)
    if len(conv_all):
        conv_all.to_csv(out / "convergence_by_rep.csv", index=False)
        conv_summary = summarize_s6_convergence_by_cell(conv_all)
        conv_summary.to_csv(out / "convergence_summary_by_cell.csv", index=False)
        print(f"[S6 analyze] → {out/'convergence_by_rep.csv'} ({len(conv_all)} reps)", flush=True)
        print_convergence_summary(conv_all, study="S6", settings=("M0", "M1"))

    fit_df = _load_fit_rows(raw)
    nested_df = _load_nested(raw)
    latent_abs_df = _load_latent_abs_rows(raw)

    if fit_df.empty:
        print("[S6 analyze] no fit rows — run sim.run_study6_rho_nm first", flush=True)
        return 1

    fit_df.to_csv(out / "fit_by_rep.csv", index=False)
    nested_df.to_csv(out / "nested_lrt_by_rep.csv", index=False)
    if not latent_abs_df.empty:
        latent_abs_df.to_csv(out / "latent_abs_by_rep.csv", index=False)

    group = ["nm", "n", "m", "key_ratio", "abs_2m_n", "rho_true"]
    fit_summary = _summarize_by_nm(fit_df, group + ["fit_setting"], FIT_METRIC_COLS)
    fit_summary.to_csv(out / "summary_by_nm_fit.csv", index=False)

    nested_summary = _summarize_by_nm(nested_df, group, NESTED_COLS + ["M1_rho_hat", "M1_rho_bias", "M0_r_g", "M0_r_t", "M1_r_g", "M1_r_t"])
    nested_summary.to_csv(out / "summary_by_nm_nested.csv", index=False)

    rho_summary = fit_summary[fit_summary["fit_setting"] == "M1"][
        [c for c in fit_summary.columns if c.startswith(("nm", "n", "m", "key_ratio", "rho_true", "rho_hat", "rho_bias"))]
    ].copy()
    rho_summary.to_csv(out / "rho_by_nm.csv", index=False)

    latent_cols = ["r_g_mean", "r_t_mean", "r_g_mc_se", "r_t_mc_se"]
    latent_summary = fit_summary[
        [c for c in fit_summary.columns if any(c.startswith(p) for p in ("nm", "n", "m", "key_ratio", "rho_true", "fit_setting")) or c in latent_cols]
    ]
    latent_summary.to_csv(out / "latent_recovery_by_nm.csv", index=False)

    if not latent_abs_df.empty:
        latent_abs_summary = _summarize_by_nm(
            latent_abs_df,
            group + ["fit_setting"],
            LATENT_ABS_COLS,
        )
        latent_abs_summary.to_csv(out / "latent_abs_by_nm.csv", index=False)

        latent_abs_pooled = _summarize_by_nm(
            latent_abs_df,
            ["rho_true", "fit_setting"],
            LATENT_ABS_COLS,
        )
        latent_abs_pooled.to_csv(out / "latent_abs_pooled.csv", index=False)

        latent_abs_delta = _paired_m0_m1_delta(latent_abs_df)
        if not latent_abs_delta.empty:
            latent_abs_delta.to_csv(out / "latent_abs_m0_minus_m1.csv", index=False)

    item_cols = [c for c in fit_summary.columns if any(c.startswith(p) for p in ("A_", "R_", "b_"))]
    item_summary = fit_summary[
        [c for c in fit_summary.columns if c in group + ["fit_setting", "n_rep"] or c in item_cols]
    ]
    item_summary.to_csv(out / "item_recovery_by_nm.csv", index=False)

    # trend-friendly wide: reject rate & mean rho_hat by nm (M1 only)
    if len(nested_df):
        trend = nested_df.groupby(["nm", "rho_true", "key_ratio"], as_index=False).agg(
            reject_rate=("reject_05", "mean"),
            correct_bic_rate=("correct_select_bic", "mean"),
            correct_lrt_rate=("correct_select_lrt", "mean"),
            mean_delta_bic=("delta_bic", "mean"),
            mean_M1_rho_hat=("M1_rho_hat", "mean"),
            mean_M1_rho_bias=("M1_rho_bias", "mean"),
            n_rep=("rep", "count"),
        )
        trend = trend.sort_values(["rho_true", "key_ratio"])
        trend.to_csv(out / "trend_by_nm.csv", index=False)

    print(
        f"[S6 analyze] fit_rows={len(fit_df)} nested_rows={len(nested_df)} "
        f"latent_abs_rows={len(latent_abs_df)} → {out}",
        flush=True,
    )
    if len(nested_df):
        for rt in sorted(nested_df["rho_true"].unique()):
            sub = nested_df[nested_df.rho_true == rt]
            valid = sub[sub["nested_lrt_valid"] == 1] if "nested_lrt_valid" in sub.columns else sub
            n_invalid = len(sub) - len(valid)
            print(
                f"  rho_true={rt}: reject_05={valid.reject_05.mean():.3f} "
                f"correct_bic={valid.correct_select_bic.mean():.3f} "
                f"mean_M1_rho_hat={sub.M1_rho_hat.mean():.3f} "
                f"invalid_lrt={n_invalid}/{len(sub)}",
                flush=True,
            )
    if not latent_abs_df.empty:
        for rt in sorted(latent_abs_df["rho_true"].unique()):
            sub = latent_abs_df[latent_abs_df.rho_true == rt]
            print(f"  latent abs rho_true={rt}:", flush=True)
            for setting in ("M0", "M1"):
                g = sub[sub.fit_setting == setting]
                print(
                    f"    {setting}: mae_t={g.mae_t.mean():.4f} rmse_t={g.rmse_t.mean():.4f} "
                    f"bias_t={g.bias_t.mean():+.4f} r_t={g.r_t.mean():.4f}",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
