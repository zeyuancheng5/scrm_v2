"""Probability and Q gradients from design matrices."""
from __future__ import annotations

import numpy as np

from estimators.scrm_h.spec import DesignBundle


def eta_from_design(bundle: DesignBundle, beta: np.ndarray) -> np.ndarray:
    eta = bundle.offset + np.einsum("ksr,r->ks", bundle.X, beta, optimize=True)
    return np.clip(eta, -75.0, 75.0)


def prob_from_design(bundle: DesignBundle, beta: np.ndarray) -> np.ndarray:
    eta = eta_from_design(bundle, beta)
    eta = eta - np.max(eta, axis=1, keepdims=True)
    exp_eta = np.exp(eta)
    denom = exp_eta.sum(axis=1, keepdims=True)
    np.maximum(denom, 1e-300, out=denom)
    return exp_eta / denom


def negQ_and_grad(
    beta: np.ndarray,
    bundle: DesignBundle,
    w: np.ndarray,
    response: np.ndarray,
    obs_term2: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """
    Q = sum_{k,j} w_kj log p_k,u_j
    grad_r = sum_k W_k bar_x_kr - N_r
    """
    p = prob_from_design(bundle, beta)
    log_p = np.log(np.maximum(p[:, response], 1e-300))
    Q = -float(np.sum(w * log_p))
    W = w.sum(axis=1)
    bar_x = np.einsum("ks,ksr->kr", p, bundle.X, optimize=True)
    if obs_term2 is None:
        obs_term2 = np.einsum("kj,kjr->r", w, bundle.X[:, response, :], optimize=True)
    grad = np.sum(W[:, None] * bar_x, axis=0) - obs_term2
    return Q, grad


def probs_from_eta(eta: np.ndarray) -> np.ndarray:
    eta = np.clip(eta, -75.0, 75.0)
    eta = eta - np.max(eta, axis=1, keepdims=True)
    exp_eta = np.exp(eta)
    denom = exp_eta.sum(axis=1, keepdims=True)
    np.maximum(denom, 1e-300, out=denom)
    return exp_eta / denom


def negQ_and_grad_eta_jac(
    eta: np.ndarray,
    jac: np.ndarray,
    w: np.ndarray,
    response: np.ndarray,
) -> tuple[float, np.ndarray]:
    """
    Same Q/grad as design form, but with η(K,S) and ∂η/∂β = jac(K,S,R)
    (for parameter-dependent designs such as ω A_s R_r θγ).
    """
    p = probs_from_eta(eta)
    log_p = np.log(np.maximum(p[:, response], 1e-300))
    Q = -float(np.sum(w * log_p))
    W = w.sum(axis=1)
    bar = np.einsum("ks,ksr->kr", p, jac, optimize=True)
    obs = np.einsum("kj,kjr->r", w, jac[:, response, :], optimize=True)
    grad = np.sum(W[:, None] * bar, axis=0) - obs
    return Q, grad
