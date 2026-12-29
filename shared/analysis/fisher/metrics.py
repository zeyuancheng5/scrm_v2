"""Canonical Fisher information scalars (I, SE, κ_I, det) for tables and plots."""
from __future__ import annotations

from typing import Dict, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

# Paper-aligned core columns (always computed for SCRM-r / SCRM-h).
FISHER_CORE_COLUMNS: tuple[str, ...] = (
    "I_gamma_joint",
    "I_theta_joint",
    "mean_I_gg",
    "mean_I_tt",
    "mean_I_gt",
    "se_gamma",
    "se_theta",
    "kappa_I",
    "mean_det",
    "mean_log_det",
)

# Legacy aliases kept in wide tables for backward compatibility.
LEGACY_FISHER_ALIASES: Dict[str, str] = {
    "mean_I_gamma_given_theta": "I_gamma_joint",
    "mean_I_theta_given_gamma": "I_theta_joint",
    "mean_se_gamma_given_theta": "se_gamma",
    "mean_se_theta_given_gamma": "se_theta",
    "mean_abs_corr_I_gt": "kappa_I",
    "mean_abs_I_gt": "mean_I_gt",
}


def fisher_summary_to_core(info: Mapping[str, float]) -> Dict[str, float]:
    """Map ``_fisher_se_summary`` output to canonical scalar names."""
    if "mean_det_abs_le_2" in info:
        mean_det = float(info["mean_det_abs_le_2"])
    else:
        mean_det = float(np.exp(float(info["mean_log_det_abs_le_2"])))
    return {
        "I_gamma_joint": float(info["mean_I_gamma_given_theta_abs_le_2"]),
        "I_theta_joint": float(info["mean_I_theta_given_gamma_abs_le_2"]),
        "mean_I_gg": float(info["mean_I_gg_abs_le_2"]),
        "mean_I_tt": float(info["mean_I_tt_abs_le_2"]),
        "mean_I_gt": float(info["mean_I_gt_abs_le_2"]),
        "se_gamma": float(info["mean_se_gamma_given_theta_abs_le_2"]),
        "se_theta": float(info["mean_se_theta_given_gamma_abs_le_2"]),
        "kappa_I": float(info["kappa_I_abs_le_2"]),
        "mean_det": mean_det,
        "mean_log_det": float(info["mean_log_det_abs_le_2"]),
        "se_gamma_at_0": float(info["se_gamma_given_theta_at_0"]),
        "se_theta_at_0": float(info["se_theta_given_gamma_at_0"]),
    }


def fisher_core_row(
    fit: Dict,
    *,
    model: str,
    summary_fn,
    abs_theta_max: float = 2.0,
) -> Dict[str, float]:
    info = summary_fn(fit, abs_theta_max=abs_theta_max)
    row = fisher_summary_to_core(info)
    row["model"] = model
    return row


def normalize_fisher_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add canonical columns from legacy names when missing."""
    out = df.copy()
    for legacy, canon in LEGACY_FISHER_ALIASES.items():
        if canon not in out.columns and legacy in out.columns:
            out[canon] = out[legacy]
    if "mean_det" not in out.columns and "mean_log_det" in out.columns:
        out["mean_det"] = np.exp(out["mean_log_det"].astype(float))
    if "kappa_I" not in out.columns and "mean_abs_corr_I_gt" in out.columns:
        out["kappa_I"] = out["mean_abs_corr_I_gt"].astype(float)
    if "se_theta" not in out.columns and "mean_se_theta_given_gamma" in out.columns:
        out["se_theta"] = out["mean_se_theta_given_gamma"]
    if "se_gamma" not in out.columns and "mean_se_gamma_given_theta" in out.columns:
        out["se_gamma"] = out["mean_se_gamma_given_theta"]
    if "I_theta_joint" not in out.columns and "mean_I_theta_given_gamma" in out.columns:
        out["I_theta_joint"] = out["mean_I_theta_given_gamma"]
    if "I_gamma_joint" not in out.columns and "mean_I_gamma_given_theta" in out.columns:
        out["I_gamma_joint"] = out["mean_I_gamma_given_theta"]
    return out


def fisher_metrics_table(
    rows: Iterable[Dict],
    *,
    study: str,
    source: str = "",
) -> pd.DataFrame:
    """Stack long-format Fisher rows with study metadata."""
    out_rows = []
    for row in rows:
        base = {k: v for k, v in row.items() if k not in FISHER_CORE_COLUMNS}
        base["study"] = study
        if source:
            base["source"] = source
        for col in FISHER_CORE_COLUMNS:
            if col in row:
                base[col] = row[col]
        out_rows.append(base)
    if not out_rows:
        return pd.DataFrame(columns=["study", "model", *FISHER_CORE_COLUMNS])
    return pd.DataFrame(out_rows)


def select_fisher_view(df: pd.DataFrame, extra: Sequence[str] = ()) -> pd.DataFrame:
    """Compact one-glance table: condition keys + model + four metric groups."""
    df = normalize_fisher_columns(df)
    keys = [
        c
        for c in (
            "study",
            "source",
            "tag",
            "unit",
            "nm",
            "kappa_s",
            "kappa_r",
            "rep",
            "model",
            "dgp",
            *extra,
        )
        if c in df.columns
    ]
    metric_cols = [c for c in FISHER_CORE_COLUMNS if c in df.columns]
    # Drop metric columns that are entirely missing (e.g. mean_I_gg on legacy emp CSV).
    metric_cols = [c for c in metric_cols if df[c].notna().any()]
    if "fisher_se_error" in df.columns and df["fisher_se_error"].notna().any():
        metric_cols = [*metric_cols, "fisher_se_error"]
    # Drop condition keys that are all-NaN for this slice (nm/kappa_* on emp rows).
    keys = [k for k in keys if k not in metric_cols and df[k].notna().any()]
    return df[keys + metric_cols]
