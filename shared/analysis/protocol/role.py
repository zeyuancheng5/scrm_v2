"""Role / construct alignment: γ↔s̄, θ↔r̄, partials, and unique R² splits."""
from __future__ import annotations

from typing import Dict, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from analysis.protocol.metrics import corr, partial_corr
from sim.score_trad import person_mean_s_r, state_to_sh

ModelKind = Literal["SCRM-r", "SCRM-h"]


def ols_r2(y: np.ndarray, *predictors: np.ndarray) -> float:
    """Coefficient of determination R² from OLS y ~ 1 + predictors."""
    y = np.asarray(y, dtype=np.float64).ravel()
    cols = [np.ones_like(y)]
    for x in predictors:
        cols.append(np.asarray(x, dtype=np.float64).ravel())
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ss_res = float(np.sum(resid * resid))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot < 1e-18:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def unique_r2(y: np.ndarray, focus: np.ndarray, other: np.ndarray) -> float:
    """Incremental (unique) R² of *focus* beyond *other* in a person-level OLS.

    uR²(focus) = R²(y ~ 1 + other + focus) − R²(y ~ 1 + other).
    """
    return ols_r2(y, focus, other) - ols_r2(y, other)


def person_mean_h(
    response_index: np.ndarray, state_design: Sequence
) -> np.ndarray:
    """Person mean of per-item hit counts h."""
    _, h = state_to_sh(response_index, state_design)
    return h.mean(axis=1).astype(np.float64)


def fairness_correctness_index(
    model: ModelKind,
    response_index: np.ndarray,
    state_design: Sequence,
) -> np.ndarray:
    """Fair Role correctness index c: r̄ for SCRM-r, h̄ for SCRM-h (same (s,h) space)."""
    _, rbar = person_mean_s_r(response_index, state_design)
    if model == "SCRM-r":
        return rbar
    return person_mean_h(response_index, state_design)


def unique_r2_metrics(
    gamma: np.ndarray,
    theta: np.ndarray,
    sbar: np.ndarray,
    c: np.ndarray,
) -> Dict[str, float]:
    """Four unique-R² splits used in empirical Role tables."""
    return {
        "uR2_s_g": unique_r2(sbar, gamma, theta),
        "uR2_s_t": unique_r2(sbar, theta, gamma),
        "uR2_c_t": unique_r2(c, theta, gamma),
        "uR2_c_g": unique_r2(c, gamma, theta),
    }


def extended_role_metrics(
    gamma: np.ndarray,
    theta: np.ndarray,
    response_index: np.ndarray,
    state_design: Sequence,
    *,
    model: ModelKind,
) -> Dict[str, float]:
    """Role partials plus unique-R² splits for fair SCRM-r vs SCRM-h comparison."""
    sbar, rbar = person_mean_s_r(response_index, state_design)
    c = fairness_correctness_index(model, response_index, state_design)
    g = np.asarray(gamma, dtype=np.float64).ravel()
    t = np.asarray(theta, dtype=np.float64).ravel()
    out = {
        **role_metrics(g, t, response_index, state_design),
        "r_t_sbar_given_g": partial_corr(t, sbar, g),
        "r_g_rbar_given_t": partial_corr(g, rbar, t),
        "r_t_c": corr(t, c),
        "r_t_c_given_g": partial_corr(t, c, g),
        "r_g_sbar_given_c": partial_corr(g, sbar, c),
        "r_t_c_given_sbar": partial_corr(t, c, sbar),
        "r_t_sbar_given_c": partial_corr(t, sbar, c),
        "r_g_c_given_sbar": partial_corr(g, c, sbar),
        "correctness_index": "rbar" if model == "SCRM-r" else "hbar",
    }
    out.update(unique_r2_metrics(g, t, sbar, c))
    return out


def role_metrics(
    gamma: np.ndarray,
    theta: np.ndarray,
    response_index: np.ndarray,
    state_design,
    true_gamma: Optional[np.ndarray] = None,
    true_theta: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    sbar, rbar = person_mean_s_r(response_index, state_design)
    g = np.asarray(gamma, dtype=np.float64).ravel()
    t = np.asarray(theta, dtype=np.float64).ravel()
    out = {
        "r_g_sbar": corr(g, sbar),
        "r_t_rbar": corr(t, rbar),
        "r_g_rbar": corr(g, rbar),
        "r_t_sbar": corr(t, sbar),
        "r_g_t": corr(g, t),
        "r_g_sbar_given_t": partial_corr(g, sbar, t),
        "r_t_rbar_given_g": partial_corr(t, rbar, g),
    }
    if true_gamma is not None and true_theta is not None:
        tg = np.asarray(true_gamma, dtype=np.float64).ravel()
        tt = np.asarray(true_theta, dtype=np.float64).ravel()
        out["r_g_true"] = corr(g, tg)
        out["r_t_true"] = corr(t, tt)
        out["r_g_true_given_t"] = partial_corr(g, tg, t)
        out["r_t_true_given_g"] = partial_corr(t, tt, g)
    return out


def role_table(
    fits: Dict[str, Dict],
    response_index: np.ndarray,
    state_design,
    tag: str = "",
    true_gamma: Optional[np.ndarray] = None,
    true_theta: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    rows = []
    for label, fit in fits.items():
        if "gamma" not in fit or "theta" not in fit:
            continue
        m = role_metrics(
            fit["gamma"],
            fit["theta"],
            response_index,
            state_design,
            true_gamma=true_gamma,
            true_theta=true_theta,
        )
        rows.append({"tag": tag, "model": label, **m})
    return pd.DataFrame(rows)
