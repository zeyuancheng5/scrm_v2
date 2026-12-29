"""Shared recovery summary from raw rep directories."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from sim.common.item_param_recovery import (
    ITEM_PARAM_ID_COLS,
    item_metrics_from_rep_dir,
    item_param_row,
)


def _enrich_meta(rep_dir: Path, meta: dict, *, recompute: bool) -> dict:
    row = dict(meta)
    need = recompute or "A_hat_mean" not in row
    if need:
        metrics = item_metrics_from_rep_dir(rep_dir, meta)
        if metrics:
            row.update(metrics)
    return row


def summarize_recovery_raw(
    raw_root: Path,
    *,
    recompute_item_metrics: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build recovery long table + item_params_by_rep from raw/**/meta.json."""
    raw_root = Path(raw_root)
    recovery_rows: list[dict] = []
    item_rows: list[dict] = []

    for mp in sorted(raw_root.glob("*/*/rep*/meta.json")):
        rep_dir = mp.parent
        meta = json.loads(mp.read_text(encoding="utf-8"))
        row = _enrich_meta(rep_dir, meta, recompute=recompute_item_metrics)
        recovery_rows.append(row)
        metrics = {k: row[k] for k in row if k.endswith(("_bias", "_rmse", "_r", "_mae", "_mean", "_sd", "_n"))}
        item_rows.append(item_param_row(meta, metrics))

    recovery = pd.DataFrame(recovery_rows)
    item_params = pd.DataFrame(item_rows)

    if not item_params.empty:
        id_cols = [c for c in ITEM_PARAM_ID_COLS if c in item_params.columns]
        metric_cols = [c for c in item_params.columns if c not in id_cols]
        item_params = item_params[id_cols + metric_cols]

    return recovery, item_params


def write_recovery_tables(
    raw_root: Path,
    out_dir: Path,
    *,
    recovery_name: str = "recovery.csv",
    item_name: str = "item_params_by_rep.csv",
    recompute_item_metrics: bool = True,
) -> tuple[Path, Path | None]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    recovery, item_params = summarize_recovery_raw(
        raw_root, recompute_item_metrics=recompute_item_metrics
    )
    recovery_path = out_dir / recovery_name
    recovery.to_csv(recovery_path, index=False)

    item_path: Path | None = None
    if not item_params.empty:
        item_path = out_dir / item_name
        item_params.to_csv(item_path, index=False)

    return recovery_path, item_path


def cell_recovery_summary(
    recovery: pd.DataFrame,
    keys: Iterable[str],
    metric_cols: Iterable[str] | None = None,
) -> pd.DataFrame:
    ok = recovery[recovery["ok"] == 1] if "ok" in recovery.columns else recovery
    if "fit_valid" in ok.columns:
        ok = ok[ok["fit_valid"] == 1]
    elif "converged" in ok.columns:
        ok = ok[ok["converged"] == 1]
    if ok.empty:
        return pd.DataFrame()
    keys = [k for k in keys if k in ok.columns]
    if metric_cols is None:
        metric_cols = [
            c
            for c in ("b_rmse", "A_rmse", "R_rmse", "r_g", "r_t", "empty_rate")
            if c in ok.columns
        ]
    else:
        metric_cols = [c for c in metric_cols if c in ok.columns]
    return ok.groupby(keys, as_index=False)[metric_cols].mean()


CONVERGENCE_BY_REP_COLS: tuple[str, ...] = (
    "nm",
    "N",
    "P",
    "layer",
    "rep",
    "converged",
    "stop_reason",
    "n_iter",
    "n_iter_coarse",
    "n_iter_fine",
    "LogLik",
    "rho_hat",
    "r_g0",
    "r_g",
    "r_t",
    "fit_valid",
)


def write_convergence_tables(
    ok: pd.DataFrame,
    out_dir: Path,
    *,
    group_keys: Iterable[str],
) -> tuple[Path | None, Path | None]:
    """Write convergence_by_rep.csv and convergence_summary.csv when columns exist."""
    if ok.empty or "converged" not in ok.columns:
        return None, None
    out_dir = Path(out_dir)
    conv_cols = [c for c in CONVERGENCE_BY_REP_COLS if c in ok.columns]
    by_rep_path = out_dir / "convergence_by_rep.csv"
    ok[conv_cols].to_csv(by_rep_path, index=False)
    keys = [k for k in group_keys if k in ok.columns]
    summary = ok.groupby(keys, as_index=False).agg(
        n_rep=("converged", "size"),
        converged_rate=("converged", "mean"),
        n_iter_mean=("n_iter", "mean"),
        LogLik_mean=("LogLik", "mean"),
    )
    summary_path = out_dir / "convergence_summary.csv"
    summary.to_csv(summary_path, index=False)
    return by_rep_path, summary_path
