"""
SCRM-r Fisher information for latent (γ, θ).

Item score (state u with loadings A_s, R_r):
    v_u = [A_s − E[A],  R_r − E[R]]ᵀ
    I(γ,θ) = Σ_u P(u) v_u v_uᵀ   (2×2)

Precision summaries from I^{-1}: SE_γ, SE_θ; Schur: I_{θ|γ}, I_{γ|θ}; det I.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from estimators.scrm_r.models import SCRM_rSpec


def _softmax_rows(eta: np.ndarray) -> np.ndarray:
    eta = np.clip(eta, -75.0, 75.0)
    eta = eta - eta.max(axis=1, keepdims=True)
    e = np.exp(eta)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-300)


def channel_AR(spec, beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    from estimators.scrm_r.models_ar import SCRM_rSpec, channel_AR_ar

    beta = np.asarray(beta, dtype=np.float64)
    if isinstance(spec, SCRM_rSpec):
        return channel_AR_ar(spec, beta)
    A = spec.a_mask @ beta[spec.a_slice]
    R = spec.rho_mask @ beta[spec.rho_slice]
    return A, R


def item_probs(
    spec: SCRM_rSpec,
    beta: np.ndarray,
    gamma: np.ndarray,
    theta: np.ndarray,
) -> np.ndarray:
    """P(u|γ,θ) shape (K, S)."""
    gamma = np.asarray(gamma, dtype=np.float64).ravel()
    theta = np.asarray(theta, dtype=np.float64).ravel()
    A, R = channel_AR(spec, beta)
    b = np.asarray(beta, dtype=np.float64)[spec.b_slice]
    eta = b[None, :] + gamma[:, None] * A[None, :] + theta[:, None] * R[None, :]
    return _softmax_rows(eta)


def item_fisher(
    spec: SCRM_rSpec,
    beta: np.ndarray,
    gamma: np.ndarray,
    theta: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Per-node item Fisher components.

    Returns
    -------
    I_gg, I_gt, I_tt : each shape (K,)
    """
    P = item_probs(spec, beta, gamma, theta)  # (K,S)
    A, R = channel_AR(spec, beta)
    EA = P @ A
    ER = P @ R
    dg = A[None, :] - EA[:, None]
    dt = R[None, :] - ER[:, None]
    I_gg = np.sum(P * dg * dg, axis=1)
    I_gt = np.sum(P * dg * dt, axis=1)
    I_tt = np.sum(P * dt * dt, axis=1)
    return I_gg, I_gt, I_tt


def test_fisher(
    specs: Sequence[SCRM_rSpec],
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
    # I^{-1} via 2×2 formula
    eps = 1e-12
    det_safe = np.maximum(det, eps)
    se_g = np.sqrt(np.maximum(I_tt, 0.0) / det_safe)
    se_t = np.sqrt(np.maximum(I_gg, 0.0) / det_safe)
    # Schur / conditional information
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
    """Return gamma_flat, theta_flat, gamma_1d, theta_1d for meshgrid (xy)."""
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
    """Extract metrics along γ≈0 as function of θ (for GPCM alignment)."""
    if tol is None:
        tol = 0.5 * (theta_1d[1] - theta_1d[0]) if len(theta_1d) > 1 else 1e-6
    # nearest γ=0 row on mesh
    g_abs = np.abs(gamma_flat)
    # for each unique theta, pick node with smallest |γ|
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


def eap_posterior_sd(
    w: np.ndarray,
    th0: np.ndarray,
    th1: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    EAP means and posterior SDs from GH posterior masses w (K,P).

    Returns gamma, theta, psd_gamma, psd_theta.
    """
    g = np.sum(w * th0[:, None], axis=0)
    t = np.sum(w * th1[:, None], axis=0)
    g2 = np.sum(w * (th0[:, None] ** 2), axis=0)
    t2 = np.sum(w * (th1[:, None] ** 2), axis=0)
    psd_g = np.sqrt(np.maximum(g2 - g * g, 0.0))
    psd_t = np.sqrt(np.maximum(t2 - t * t, 0.0))
    return g, t, psd_g, psd_t
