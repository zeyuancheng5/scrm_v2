"""Correlations, partial correlations, IC helpers."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """r(x,y|z) via residual correlation."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    z = np.asarray(z, dtype=np.float64).ravel()
    Z = np.column_stack([np.ones_like(z), z])
    bx, *_ = np.linalg.lstsq(Z, x, rcond=None)
    by, *_ = np.linalg.lstsq(Z, y, rcond=None)
    rx = x - Z @ bx
    ry = y - Z @ by
    return corr(rx, ry)


def orient_1d(est: np.ndarray, target: np.ndarray) -> np.ndarray:
    e = np.asarray(est, dtype=np.float64).copy()
    if corr(e, target) < 0:
        e = -e
    return e


def latent_metrics_scrm_r(
    est_g: np.ndarray,
    est_t: np.ndarray,
    true_g: np.ndarray,
    true_t: np.ndarray,
    sbar: np.ndarray,
    rbar: np.ndarray,
) -> Dict[str, float]:
    return {
        "r_g_true": corr(est_g, true_g),
        "r_t_true": corr(est_t, true_t),
        "r_g_sbar": corr(est_g, sbar),
        "r_t_rbar": corr(est_t, rbar),
        "r_g_t_hat": corr(est_g, est_t),
        "r_g_t_true": corr(true_g, true_t),
        "rmse_g": float(np.sqrt(np.mean((est_g - true_g) ** 2))),
        "rmse_t": float(np.sqrt(np.mean((est_t - true_t) ** 2))),
    }


def latent_metrics_1d(
    est: np.ndarray,
    true_g: np.ndarray,
    true_t: np.ndarray,
    sbar: np.ndarray,
    rbar: np.ndarray,
) -> Dict[str, float]:
    e = orient_1d(est, true_t)
    return {
        "r_vartheta_t": corr(e, true_t),
        "r_vartheta_g": corr(e, true_g),
        "r_vartheta_g_given_t": partial_corr(e, true_g, true_t),
        "r_vartheta_sbar": corr(e, sbar),
        "r_vartheta_rbar": corr(e, rbar),
        "rmse_t": float(np.sqrt(np.mean((e - true_t) ** 2))),
    }


def ic_from_ll(ll: float, n_param: int, P: int) -> Dict[str, float]:
    neg2 = -2.0 * ll
    return {
        "LogLik": float(ll),
        "neg2LL": float(neg2),
        "AIC": float(neg2 + 2 * n_param),
        "BIC": float(neg2 + np.log(P) * n_param),
        "CAIC": float(neg2 + n_param * (np.log(P) + 1)),
        "param_count": int(n_param),
    }
