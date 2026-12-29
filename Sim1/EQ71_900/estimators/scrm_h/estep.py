"""E-step: posterior weights over 2D Gauss–Hermite nodes."""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import logsumexp

from estimators.scrm_h.lik import prob_from_design, probs_from_eta
from estimators.scrm_h.spec import DesignBundle, ItemModelSpec

try:
    from numba import njit

    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _HAS_NUMBA = False


if _HAS_NUMBA:

    @njit(cache=True, fastmath=True)
    def _softmax_logp_obs(X, offset, beta, response):
        """X:(K,S,R) offset:(K,S) beta:(R,) response:(P,) → log p_k(u_j) as (K,P)."""
        K, S, R = X.shape
        P = response.shape[0]
        out = np.empty((K, P), dtype=np.float64)
        for k in range(K):
            vmax = -1e300
            eta = np.empty(S, dtype=np.float64)
            for s in range(S):
                acc = offset[k, s]
                for r in range(R):
                    acc += X[k, s, r] * beta[r]
                if acc > 75.0:
                    acc = 75.0
                elif acc < -75.0:
                    acc = -75.0
                eta[s] = acc
                if acc > vmax:
                    vmax = acc
            denom = 0.0
            for s in range(S):
                eta[s] = np.exp(eta[s] - vmax)
                denom += eta[s]
            if denom < 1e-300:
                denom = 1e-300
            lden = np.log(denom)
            for j in range(P):
                u = response[j]
                eu = eta[u]
                if eu < 1e-300:
                    eu = 1e-300
                out[k, j] = np.log(eu) - lden
        return out

else:  # pragma: no cover
    _softmax_logp_obs = None


def can_use_cached_estep(
    specs: Sequence[ItemModelSpec],
    *,
    use_testlet: bool,
    est_cov: bool,
) -> bool:
    """Linear fixed-cov designs (SCRM-h/SCRM-r-style): cache X across EM iterations."""
    if use_testlet:
        return False
    return not any(
        getattr(sp, "design_depends_on_beta", False) or getattr(sp, "uses_testlet", False)
        for sp in specs
    )


def build_cached_bundles(
    specs: Sequence[ItemModelSpec],
    th0: np.ndarray,
    th1: np.ndarray,
) -> List[DesignBundle]:
    return [sp.build_design(th0, th1) for sp in specs]


def e_step_cached(
    specs: Sequence[ItemModelSpec],
    params: Sequence[np.ndarray],
    response_index: np.ndarray,
    bundles: Sequence[DesignBundle],
    weight: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """E-step with prebuilt linear designs; Numba logits when available."""
    N = len(specs)
    P = response_index.shape[0]
    K = bundles[0].X.shape[0]
    itemsum = np.zeros((K, P), dtype=np.float64)
    for i in range(N):
        X = np.ascontiguousarray(bundles[i].X, dtype=np.float64)
        off = np.ascontiguousarray(bundles[i].offset, dtype=np.float64)
        beta = np.asarray(params[i], dtype=np.float64)
        resp = np.ascontiguousarray(response_index[:, i], dtype=np.int64)
        if _HAS_NUMBA:
            itemsum += _softmax_logp_obs(X, off, beta, resp)
        else:
            eta = off + X @ beta
            eta = np.clip(eta, -75.0, 75.0)
            eta = eta - eta.max(axis=1, keepdims=True)
            exp_eta = np.exp(eta)
            p = exp_eta / np.maximum(exp_eta.sum(axis=1, keepdims=True), 1e-300)
            itemsum += np.log(np.maximum(p[:, resp], 1e-300))
    itemsum += np.log(np.maximum(weight, 1e-300))[:, None]
    lse = logsumexp(itemsum, axis=0)
    w = np.exp(itemsum - lse)
    return w, float(np.sum(lse))


def e_step(
    specs: Sequence[ItemModelSpec],
    params: Sequence[np.ndarray],
    response_index: np.ndarray,
    th0: np.ndarray,
    th1: np.ndarray,
    weight: np.ndarray,
    th2: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, List]:
    """
    Returns
    -------
    w : (K, P) posterior weights
    mml_LL : scalar marginal log-likelihood
    bundles : list of DesignBundle (reused in M-step)

    th2 : optional ξ quadrature nodes for testlet models.
    """
    N = len(specs)
    P = response_index.shape[0]
    K = th0.shape[0]
    itemsum = np.zeros((K, P), dtype=np.float64)
    bundles = []
    for i in range(N):
        sp = specs[i]
        beta = params[i]
        if getattr(sp, "design_depends_on_beta", False) and hasattr(sp, "eta_and_jac"):
            eta, _ = sp.eta_and_jac(th0, th1, beta)
            # still build a design bundle (for M-step linear path / cache); omega M-step
            # uses eta_and_jac directly.
            bundle = sp.build_design(th0, th1, beta=beta)
            p = probs_from_eta(eta)
        elif getattr(sp, "uses_testlet", False):
            if th2 is None:
                raise ValueError(f"spec {sp.name} requires th2 (testlet ξ nodes)")
            bundle = sp.build_design(th0, th1, th2=th2)
            p = prob_from_design(bundle, beta)
        else:
            bundle = sp.build_design(th0, th1)
            p = prob_from_design(bundle, beta)
        bundles.append(bundle)
        itemsum += np.log(np.maximum(p[:, response_index[:, i]], 1e-300))
    itemsum += np.log(np.maximum(weight, 1e-300))[:, None]
    lse = logsumexp(itemsum, axis=0)
    w = np.exp(itemsum - lse)
    return w, float(np.sum(lse)), bundles
