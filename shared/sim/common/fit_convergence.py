"""Explicit per-fit convergence fields for S3/S6 (no coarse ok masking)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping

import pandas as pd

CONVERGENCE_SCALAR_FIELDS: tuple[str, ...] = (
    "converged",
    "stop_reason",
    "n_iter",
    "last_nll_rate",
    "last_param_change",
    "stable_iter",
    "stable_min_hits",
    "require_both_criteria",
    "parameter_change_only",
    "rho_change_included",
    "fit_valid",
)


def is_fit_converged(fit: Mapping[str, Any]) -> bool:
    mf = fit.get("modelfit", {})
    tech = fit.get("technical", {})
    return bool(mf.get("converged", tech.get("converged", False)))


def convergence_from_fit(fit: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract convergence diagnostics from an estimator fit dict."""
    mf = fit.get("modelfit", {})
    tech = fit.get("technical", {})
    n_iter = mf.get("n_iter")
    if n_iter is None:
        n_iter = tech.get("itertime", 0)
    rec: Dict[str, Any] = {
        "converged": int(is_fit_converged(fit)),
        "stop_reason": str(mf.get("stop_reason", tech.get("stop_reason", ""))),
        "n_iter": int(n_iter or 0),
    }
    for k in ("last_nll_rate", "last_param_change"):
        if k in mf:
            rec[k] = float(mf[k])
    for k in (
        "stable_iter",
        "stable_min_hits",
        "require_both_criteria",
        "parameter_change_only",
        "rho_change_included",
    ):
        if k in tech:
            rec[k] = tech[k]
    return rec


def rep_complete(meta: Mapping[str, Any]) -> bool:
    """Worker finished and artifacts were written."""
    if "rep_complete" in meta:
        return int(meta["rep_complete"]) == 1
    return int(meta.get("ok", 0)) == 1 and not meta.get("error")


RECOVERY_FIT_META_FIELDS: tuple[str, ...] = (
    "converged",
    "stop_reason",
    "n_iter",
    "LogLik",
    "rho_hat",
    "r_g0",
    "fit_valid",
)


def meta_has_recovery_fit_record(meta: Mapping[str, Any], rep_dir: Path | str | None = None) -> bool:
    """True when rep meta (and optional fit/meta.json) has full S1/S2 fit diagnostics."""
    if not all(k in meta for k in RECOVERY_FIT_META_FIELDS):
        return False
    if rep_dir is not None:
        fit_meta = Path(rep_dir) / "fit" / "meta.json"
        if not fit_meta.is_file():
            return False
    return True


def flatten_model_convergence(rows_by_model: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Flatten ic-row convergence fields: converged_SCRM-r_rho0, stop_reason_NRM, …"""
    out: Dict[str, Any] = {}
    for model, row in rows_by_model.items():
        for k in CONVERGENCE_SCALAR_FIELDS:
            if k not in row:
                continue
            val = row[k]
            if k == "stop_reason":
                out[f"stop_reason_{model}"] = str(val)
            else:
                out[f"{k}_{model}"] = val
    return out


def s6_rep_meta_convergence(row_m0: Mapping[str, Any], row_m1: Mapping[str, Any]) -> Dict[str, Any]:
    """Rep-level S6 convergence summary (explicit M0/M1)."""
    meta: Dict[str, Any] = {}
    for prefix, row in (("M0", row_m0), ("M1", row_m1)):
        meta[f"{prefix}_converged"] = int(row.get("converged", 0))
        meta[f"{prefix}_stop_reason"] = str(row.get("stop_reason", ""))
        meta[f"{prefix}_n_iter"] = int(row.get("n_iter", 0))
        if "last_nll_rate" in row:
            meta[f"{prefix}_last_nll_rate"] = float(row["last_nll_rate"])
        if "last_param_change" in row:
            meta[f"{prefix}_last_param_change"] = float(row["last_param_change"])
        meta[f"{prefix}_LogLik"] = float(row.get("LogLik", float("nan")))
        meta[f"{prefix}_fit_valid"] = int(
            row.get("fit_valid", row.get("m0_converged", row.get("m1_fit_valid", 0)))
        )
    meta["M0_m0_converged"] = int(row_m0.get("m0_converged", row_m0.get("converged", 0)))
    for key in (
        "m1_attempts",
        "m1_best_attempt",
        "m1_n_converged",
        "m1_n_nested_ok",
        "m1_n_ll_fail",
        "m1_fit_valid",
        "LogLik_M0",
        "m1_nested_ll_tolerance",
        "m1_raw_LogLik",
        "m1_raw_ll_gap",
        "m1_comparison_LogLik",
        "m1_ll_clamped",
        "m1_best_converged_attempt",
    ):
        if key in row_m1:
            meta[f"M1_{key}"] = row_m1[key]
    return meta


def load_s3_convergence_by_rep(raw_root: Path) -> pd.DataFrame:
    """One row per rep: converged / n_iter / stop_reason for each fit model."""
    rows: list[dict] = []
    for ic_path in sorted(raw_root.glob("**/ic.csv")):
        rep_dir = ic_path.parent
        meta_path = rep_dir / "meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("study") != "S3":
            continue
        base = {
            k: meta.get(k)
            for k in ("unit", "truth", "P", "N", "rep", "rep_complete", "selection_valid", "sec")
        }
        ic_df = pd.read_csv(ic_path)
        for _, r in ic_df.iterrows():
            model = str(r["model"])
            for field in ("converged", "n_iter", "stop_reason"):
                if field in r and pd.notna(r[field]):
                    col = f"stop_reason_{model}" if field == "stop_reason" else f"{field}_{model}"
                    base[col] = r[field]
        rows.append(base)
    return pd.DataFrame(rows)


def summarize_convergence_by_cell(
    conv_df: pd.DataFrame,
    *,
    group_cols: tuple[str, ...],
    models: tuple[str, ...],
) -> pd.DataFrame:
    """Per-cell convergence rates and mean n_iter by model."""
    if conv_df.empty:
        return conv_df
    parts: list[dict] = []
    cols = [c for c in group_cols if c in conv_df.columns]
    for keys, g in conv_df.groupby(cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec = dict(zip(cols, keys))
        rec["n_rep"] = len(g)
        for model in models:
            ccol = f"converged_{model}"
            ncol = f"n_iter_{model}"
            scol = f"stop_reason_{model}"
            if ccol in g.columns:
                rec[f"converged_rate_{model}"] = float(g[ccol].astype(float).mean())
            if ncol in g.columns:
                rec[f"n_iter_mean_{model}"] = float(g[ncol].astype(float).mean())
            if scol in g.columns:
                for reason, cnt in g[scol].fillna("").astype(str).value_counts().items():
                    rec[f"stop_rate_{model}__{reason}"] = float(cnt / len(g))
        parts.append(rec)
    out = pd.DataFrame(parts)
    if "P" in out.columns:
        return out.sort_values([c for c in ("P", "unit", "truth") if c in out.columns])
    return out


def load_s6_convergence_by_rep(raw_root: Path) -> pd.DataFrame:
    """One row per S6 rep with M0/M1 converged, n_iter, stop_reason."""
    rows: list[dict] = []
    for mp in sorted(raw_root.glob("*/*/rep*/meta.json")):
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if meta.get("level") != "rep" or meta.get("study") != "S6":
            continue
        row = {
            k: meta.get(k)
            for k in (
                "nm",
                "n",
                "m",
                "key_ratio",
                "rho_true",
                "rep",
                "rep_complete",
                "nested_lrt_valid",
                "sec",
                "M0_converged",
                "M0_n_iter",
                "M0_stop_reason",
                "M1_converged",
                "M1_n_iter",
                "M1_stop_reason",
                "M1_m1_fit_valid",
                "M1_m1_attempts",
                "M1_m1_n_converged",
                "M1_m1_n_nested_ok",
                "M1_m1_n_ll_fail",
            )
        }
        rows.append(row)
    return pd.DataFrame(rows)


def print_convergence_summary(
    conv_df: pd.DataFrame,
    *,
    study: str,
    models: tuple[str, ...] | None = None,
    settings: tuple[str, ...] | None = None,
) -> None:
    """Print per-model converged rate and mean n_iter to stdout."""
    if conv_df.empty:
        print(f"[{study} convergence] no rows", flush=True)
        return
    print(f"[{study} convergence] n_rep={len(conv_df)}", flush=True)
    if models:
        for model in models:
            ccol = f"converged_{model}"
            ncol = f"n_iter_{model}"
            if ccol not in conv_df.columns:
                continue
            rate = float(conv_df[ccol].astype(float).mean())
            nit = float(conv_df[ncol].astype(float).mean()) if ncol in conv_df.columns else float("nan")
            print(f"  {model}: converged={100 * rate:.1f}%  n_iter_mean={nit:.1f}", flush=True)
    if settings:
        for setting in settings:
            ccol = f"{setting}_converged"
            ncol = f"{setting}_n_iter"
            if ccol not in conv_df.columns:
                continue
            rate = float(conv_df[ccol].astype(float).mean())
            nit = float(conv_df[ncol].astype(float).mean()) if ncol in conv_df.columns else float("nan")
            sr = conv_df.get(f"{setting}_stop_reason")
            top_stop = ""
            if sr is not None:
                top = sr.fillna("").astype(str).value_counts().head(2)
                top_stop = "  stops=" + ", ".join(f"{k}:{v}" for k, v in top.items())
            print(
                f"  {setting}: converged={100 * rate:.1f}%  n_iter_mean={nit:.1f}{top_stop}",
                flush=True,
            )


def summarize_s6_convergence_by_cell(conv_df: pd.DataFrame) -> pd.DataFrame:
    if conv_df.empty:
        return conv_df
    parts: list[dict] = []
    for keys, g in conv_df.groupby(["nm", "rho_true"], sort=True):
        nm, rho = keys
        rec = {"nm": nm, "rho_true": rho, "n_rep": len(g)}
        for setting in ("M0", "M1"):
            ccol = f"{setting}_converged"
            ncol = f"{setting}_n_iter"
            scol = f"{setting}_stop_reason"
            if ccol in g.columns:
                rec[f"converged_rate_{setting}"] = float(g[ccol].astype(float).mean())
            if ncol in g.columns:
                rec[f"n_iter_mean_{setting}"] = float(g[ncol].astype(float).mean())
            if scol in g.columns:
                for reason, cnt in g[scol].fillna("").astype(str).value_counts().items():
                    rec[f"stop_rate_{setting}__{reason}"] = float(cnt / len(g))
        if "nested_lrt_valid" in g.columns:
            rec["nested_lrt_valid_rate"] = float(g["nested_lrt_valid"].astype(float).mean())
        parts.append(rec)
    return pd.DataFrame(parts)
