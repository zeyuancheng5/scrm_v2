"""
SCRM-h (Add) Fisher information for latent (γ, θ).

Item score u with loadings A_s, C_h:
    v_u = [A_s − E[A],  C_h − E[C]]ᵀ
    I(γ,θ) = Σ_u P(u) v_u v_uᵀ   (2×2)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from estimators.scrm_h.models import AddSpec


def _softmax_rows(eta: np.ndarray) -> np.ndarray:
    eta = np.clip(eta, -75.0, 75.0)
    eta = eta - eta.max(axis=1, keepdims=True)
    e = np.exp(eta)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-300)


def channel_AC(spec: AddSpec, beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    from estimators.scrm_h.models_ar import SCRM_hSpec, channel_AC_ar

    beta = np.asarray(beta, dtype=np.float64)
    if isinstance(spec, SCRM_hSpec):
        return channel_AC_ar(spec, beta)
    A = spec.a_mask @ beta[spec.a_slice]
    C = spec.c_mask @ beta[spec.c_slice]
    return A, C


def item_probs(
    spec: AddSpec,
    beta: np.ndarray,
    gamma: np.ndarray,
    theta: np.ndarray,
) -> np.ndarray:
    """P(u|γ,θ) shape (K, S)."""
    gamma = np.asarray(gamma, dtype=np.float64).ravel()
    theta = np.asarray(theta, dtype=np.float64).ravel()
    A, C = channel_AC(spec, beta)
    b = np.asarray(beta, dtype=np.float64)[spec.b_slice]
    eta = b[None, :] + gamma[:, None] * A[None, :] + theta[:, None] * C[None, :]
    return _softmax_rows(eta)


def item_fisher(
    spec: AddSpec,
    beta: np.ndarray,
    gamma: np.ndarray,
    theta: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-node item Fisher components I_gg, I_gt, I_tt each shape (K,)."""
    P = item_probs(spec, beta, gamma, theta)
    A, C = channel_AC(spec, beta)
    EA = P @ A
    EC = P @ C
    dg = A[None, :] - EA[:, None]
    dt = C[None, :] - EC[:, None]
    I_gg = np.sum(P * dg * dg, axis=1)
    I_gt = np.sum(P * dg * dt, axis=1)
    I_tt = np.sum(P * dt * dt, axis=1)
    return I_gg, I_gt, I_tt


def test_fisher(
    specs: Sequence[AddSpec],
    params: Sequence[np.ndarray],
    gamma: np.ndarray,
    theta: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Sum item Fisher over the test; also SE and Schur complements."""
    gamma = np.asarray(gamma, dtype=np.float64).ravel()
    theta = np.asarray(theta, dtype=np.float64).ravel()
    K = gamma.shape[0]
    I_gg = np.zeros(K, dtype=np.float64)
    I_gt = np.zeros(K, dtype=np.float64)
    I_tt = np.zeros(K, dtype=np.float64)
    item_det = []
    for sp, beta in zip(specs, params):
        g, gt, t = item_fisher(sp, beta, gamma, theta)
        I_gg += g
        I_gt += gt
        I_tt += t
        item_det.append(g * t - gt * gt)

    det = I_gg * I_tt - I_gt * I_gt
    eps = 1e-12
    det_safe = np.maximum(det, eps)
    se_g = np.sqrt(np.maximum(I_tt, 0.0) / det_safe)
    se_t = np.sqrt(np.maximum(I_gg, 0.0) / det_safe)
    I_g_given_t = I_gg - I_gt * I_gt / np.maximum(I_tt, eps)
    I_t_given_g = I_tt - I_gt * I_gt / np.maximum(I_gg, eps)
    se_g_given_t = 1.0 / np.sqrt(np.maximum(I_g_given_t, eps))
    se_t_given_g = 1.0 / np.sqrt(np.maximum(I_t_given_g, eps))

    return {
        "I_gg": I_gg,
        "I_gt": I_gt,
        "I_tt": I_tt,
        "det": det,
        "se_gamma": se_g,
        "se_theta": se_t,
        "I_gamma_given_theta": I_g_given_t,
        "I_theta_given_gamma": I_t_given_g,
        "se_gamma_given_theta": se_g_given_t,
        "se_theta_given_gamma": se_t_given_g,
        "item_det": np.asarray(item_det, dtype=np.float64),
    }


def make_latent_grid(
    border: Tuple[float, float] = (-4.0, 4.0),
    K: int = 61,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    axis = np.linspace(border[0], border[1], K)
    G, T = np.meshgrid(axis, axis, indexing="xy")
    return G.ravel(), T.ravel(), axis, axis


def slice_gamma0(
    info: Dict[str, np.ndarray],
    gamma_flat: np.ndarray,
    theta_flat: np.ndarray,
    theta_1d: np.ndarray,
    tol: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """Extract metrics along γ≈0 as function of θ."""
    if tol is None:
        tol = 0.5 * (theta_1d[1] - theta_1d[0]) if len(theta_1d) > 1 else 1e-6
    g_abs = np.abs(gamma_flat)
    out_keys = [
        "I_gg",
        "I_gt",
        "I_tt",
        "det",
        "se_gamma",
        "se_theta",
        "I_theta_given_gamma",
        "se_theta_given_gamma",
        "I_gamma_given_theta",
        "se_gamma_given_theta",
    ]
    rows = {k: [] for k in out_keys}
    th_out = []
    for th in theta_1d:
        mask = np.abs(theta_flat - th) <= tol
        if not np.any(mask):
            continue
        idx = np.where(mask)[0]
        j = idx[np.argmin(g_abs[idx])]
        th_out.append(th)
        for k in out_keys:
            rows[k].append(float(info[k][j]))
    rows["theta"] = np.asarray(th_out, dtype=np.float64)
    for k in out_keys:
        rows[k] = np.asarray(rows[k], dtype=np.float64)
    return rows
