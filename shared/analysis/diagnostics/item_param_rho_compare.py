"""Compare SCRM item parameters: rho=0 vs free Corr(gamma, theta)."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from estimators.scrm_h.models_ar import SCRM_hSpec
from estimators.scrm_r.models_ar import SCRM_rSpec


def _vec_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if len(a) != len(b) or len(a) < 2:
        return float("nan")
    if float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _vec_rmse(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(a, dtype=np.float64).ravel() - np.asarray(b, dtype=np.float64).ravel()
    return float(np.sqrt(np.mean(d * d)))


def _item_param_compare_rows(
    specs: Sequence,
    params0: Sequence[np.ndarray],
    params1: Sequence[np.ndarray],
    *,
    unit: str,
    second_channel: str,
) -> List[dict]:
    rows: List[dict] = []
    for i, sp in enumerate(specs):
        b0 = np.asarray(params0[i][sp.b_slice], dtype=np.float64)
        b1 = np.asarray(params1[i][sp.b_slice], dtype=np.float64)
        a0 = np.asarray(params0[i][sp.A_slice], dtype=np.float64)
        a1 = np.asarray(params1[i][sp.A_slice], dtype=np.float64)
        ch_slice = sp.R_slice if second_channel == "R" else sp.C_slice
        c0 = np.asarray(params0[i][ch_slice], dtype=np.float64)
        c1 = np.asarray(params1[i][ch_slice], dtype=np.float64)
        rows.append(
            {
                "unit": unit,
                "item": i + 1,
                "m": int(sp.m),
                "n": int(sp.n),
                "spanA0": float(a0.max() - a0.min()),
                "spanA1": float(a1.max() - a1.min()),
                f"span{second_channel}0": float(c0.max() - c0.min()),
                f"span{second_channel}1": float(c1.max() - c1.min()),
                "d_spanA": float((a1.max() - a1.min()) - (a0.max() - a0.min())),
                f"d_span{second_channel}": float(
                    (c1.max() - c1.min()) - (c0.max() - c0.min())
                ),
                "r_A": _vec_corr(a0, a1),
                f"r_{second_channel}": _vec_corr(c0, c1),
                "r_b": _vec_corr(b0, b1),
                "rmse_A": _vec_rmse(a0, a1),
                f"rmse_{second_channel}": _vec_rmse(c0, c1),
                "rmse_b": _vec_rmse(b0, b1),
            }
        )
    return rows


def item_param_compare_table(
    specs: Sequence[SCRM_rSpec],
    params0: Sequence[np.ndarray],
    params1: Sequence[np.ndarray],
    *,
    unit: str,
) -> pd.DataFrame:
    """Per-item A/R/b agreement between two SCRM-r fits on the same data."""
    return pd.DataFrame(
        _item_param_compare_rows(specs, params0, params1, unit=unit, second_channel="R")
    )


def scrm_h_item_param_compare_table(
    specs: Sequence[SCRM_hSpec],
    params0: Sequence[np.ndarray],
    params1: Sequence[np.ndarray],
    *,
    unit: str,
) -> pd.DataFrame:
    """Per-item A/C/b agreement between two SCRM-h fits on the same data."""
    return pd.DataFrame(
        _item_param_compare_rows(specs, params0, params1, unit=unit, second_channel="C")
    )


def summarize_item_param_compare(
    df: pd.DataFrame,
    *,
    second_channel: str = "R",
) -> pd.DataFrame:
    """Unit-level means for item_param_compare_table."""
    if df.empty:
        return df
    ch = second_channel
    rows = []
    for unit, g in df.groupby("unit", sort=False):
        rows.append(
            {
                "unit": unit,
                "n_items": int(len(g)),
                "mean_r_A": float(g["r_A"].mean()),
                f"mean_r_{ch}": float(g[f"r_{ch}"].mean()),
                "mean_r_b": float(g["r_b"].mean()),
                "mean_rmse_A": float(g["rmse_A"].mean()),
                f"mean_rmse_{ch}": float(g[f"rmse_{ch}"].mean()),
                "mean_rmse_b": float(g["rmse_b"].mean()),
                "mean_d_spanA": float(g["d_spanA"].mean()),
                f"mean_d_span{ch}": float(g[f"d_span{ch}"].mean()),
            }
        )
    return pd.DataFrame(rows)


def core_diff_summary_row(
    unit: str,
    *,
    rho_hat: float,
    r_eap_g: float,
    r_eap_t: float,
    r_gt_0: float,
    r_gt_free: float,
    item_cmp: pd.DataFrame,
    second_channel: str = "R",
) -> dict:
    summ = summarize_item_param_compare(item_cmp, second_channel=second_channel)
    row = summ[summ["unit"] == unit].iloc[0]
    ch = second_channel
    return {
        "unit": unit,
        "rho_hat": rho_hat,
        "r_eap_g": r_eap_g,
        "r_eap_t": r_eap_t,
        "r_gt_0": r_gt_0,
        "r_gt_free": r_gt_free,
        "mean_r_A": float(row["mean_r_A"]),
        f"mean_r_{ch}": float(row[f"mean_r_{ch}"]),
        "mean_r_b": float(row["mean_r_b"]),
        "mean_rmse_A": float(row["mean_rmse_A"]),
        f"mean_rmse_{ch}": float(row[f"mean_rmse_{ch}"]),
        "mean_rmse_b": float(row["mean_rmse_b"]),
        "mean_dspanA": float(row["mean_d_spanA"]),
        f"mean_dspan{ch}": float(row[f"mean_d_span{ch}"]),
    }


def pack_fit(fit: Dict) -> Dict:
    return {
        "params": fit["params"],
        "specs": fit["specs"],
        "gamma": np.asarray(fit["theta_s"], dtype=np.float64).ravel(),
        "theta": np.asarray(fit["theta_h"], dtype=np.float64).ravel(),
        "cov_est": float(fit.get("cov_est", 0.0)),
        "modelfit": dict(fit["modelfit"]),
        "technical": dict(fit.get("technical", {})),
    }
