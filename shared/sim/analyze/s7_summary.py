"""Summarize Study 7 monotonicity-sensitivity results."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from paths import ROOT

OUT = ROOT.parent / "Supplement_4_Zero_Increments" / "generated"


def _aggregate(recovery: pd.DataFrame) -> pd.DataFrame:
    valid = recovery[(recovery["ok"] == 1) & (recovery["fit_valid"] == 1)].copy()
    metrics = [
        "r_g",
        "r_t",
        "r_gamma_with_true_theta",
        "r_theta_with_true_gamma",
        "b_rmse",
        "A_rmse",
        "R_rmse",
        "LogLik",
        "n_iter",
        "last_param_change",
        "empty_rate",
        "true_s_min_diff",
        "true_r_min_diff",
        "hat_s_min_diff",
        "hat_r_min_diff",
        "hat_s_boundary_n",
        "hat_r_boundary_n",
    ]
    metrics = [column for column in metrics if column in valid.columns]
    if valid.empty:
        return pd.DataFrame()
    grouped = valid.groupby("condition", sort=False)[metrics].agg(["mean", "std", "median"])
    grouped.columns = [f"{column}_{stat}" for column, stat in grouped.columns]
    grouped = grouped.reset_index()
    counts = recovery.groupby("condition", sort=False).agg(
        n_generated=("rep", "size"),
        n_ok=("ok", "sum"),
        convergence_rate=("converged", "mean"),
        valid_rate=("fit_valid", "mean"),
    ).reset_index()
    return counts.merge(grouped, on="condition", how="left")


def _paired_differences(recovery: pd.DataFrame) -> pd.DataFrame:
    valid = recovery[(recovery["ok"] == 1) & (recovery["fit_valid"] == 1)].copy()
    metrics = [column for column in ("r_g", "r_t", "A_rmse", "R_rmse", "LogLik", "n_iter") if column in valid]
    rows = []
    baseline = valid[valid["condition"] == "monotone"].set_index("rep")
    for condition in ("s_local_reversal", "r_local_reversal"):
        comparison = valid[valid["condition"] == condition].set_index("rep")
        common = baseline.index.intersection(comparison.index)
        for metric in metrics:
            difference = comparison.loc[common, metric] - baseline.loc[common, metric]
            rows.append(
                {
                    "condition": condition,
                    "metric": metric,
                    "n_pairs": int(difference.size),
                    "mean_difference_vs_monotone": float(difference.mean()),
                    "sd_difference": float(difference.std(ddof=1)),
                    "median_difference": float(difference.median()),
                    "q05_difference": float(difference.quantile(0.05)),
                    "q95_difference": float(difference.quantile(0.95)),
                }
            )
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Summarize S7")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    out = Path(args.out)
    recovery_path = out / "recovery_by_rep.csv"
    recovery = pd.read_csv(recovery_path)
    summary = _aggregate(recovery)
    paired = _paired_differences(recovery)
    summary.to_csv(out / "summary_by_condition.csv", index=False)
    paired.to_csv(out / "paired_differences.csv", index=False)
    diagnostics = recovery[
        [
            column
            for column in recovery.columns
            if column
            in {"condition", "rep", "ok", "converged", "fit_valid", "stop_reason"}
            or column.startswith("true_s_")
            or column.startswith("true_r_")
            or column.startswith("hat_s_")
            or column.startswith("hat_r_")
        ]
    ]
    diagnostics.to_csv(out / "channel_diagnostics_by_rep.csv", index=False)
    print(f"[S7 analyze] {len(recovery)} rows; {len(summary)} conditions; {len(paired)} paired summaries", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
