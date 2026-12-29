"""Fast η / softmax / negQ+grad using aggregated posterior counts N[k,u]."""
from __future__ import annotations

import numpy as np

try:
    from numba import njit

    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _HAS_NUMBA = False


def aggregate_Nku(w: np.ndarray, response: np.ndarray, S: int) -> np.ndarray:
    """N[k,u] = sum_{j: u_j=u} w[k,j].  Shape (K,S)."""
    K = w.shape[0]
    Nku = np.zeros((K, S), dtype=np.float64)
    response = np.asarray(response, dtype=np.int64)
    for u in range(S):
        mask = response == u
        if np.any(mask):
            Nku[:, u] = w[:, mask].sum(axis=1)
    return Nku


if _HAS_NUMBA:

    @njit(cache=True, fastmath=True)
    def _negQ_grad_Nku(X, offset, beta, Nku, W, obs):
        """
        X:(K,S,R) offset:(K,S) beta:(R,) Nku:(K,S) W:(K,) obs:(R,)
        Q = -sum_{k,u} Nku log p;  grad = sum_k W_k E[X] - obs
        """
        K, S, R = X.shape
        p = np.empty((K, S), dtype=np.float64)
        grad = np.zeros(R, dtype=np.float64)
        Q = 0.0

        for k in range(K):
            vmax = -1e300
            for s in range(S):
                acc = offset[k, s]
                for r in range(R):
                    acc += X[k, s, r] * beta[r]
                if acc > 75.0:
                    acc = 75.0
                elif acc < -75.0:
                    acc = -75.0
                p[k, s] = acc
                if acc > vmax:
                    vmax = acc
            denom = 0.0
            for s in range(S):
                e = np.exp(p[k, s] - vmax)
                p[k, s] = e
                denom += e
            if denom < 1e-300:
                denom = 1e-300
            inv = 1.0 / denom
            for s in range(S):
                p[k, s] *= inv
                n = Nku[k, s]
                if n != 0.0:
                    pj = p[k, s]
                    if pj < 1e-300:
                        pj = 1e-300
                    Q -= n * np.log(pj)
            wk = W[k]
            for r in range(R):
                acc = 0.0
                for s in range(S):
                    acc += p[k, s] * X[k, s, r]
                grad[r] += wk * acc
        for r in range(R):
            grad[r] -= obs[r]
        return Q, grad

else:  # pragma: no cover
    _negQ_grad_Nku = None


def negQ_and_grad_numpy(X, offset, beta, Nku, W, obs):
    """BLAS-friendly reference using aggregated Nku."""
    eta = offset + X @ beta
    eta = np.clip(eta, -75.0, 75.0)
    eta = eta - eta.max(axis=1, keepdims=True)
    exp_eta = np.exp(eta)
    p = exp_eta / np.maximum(exp_eta.sum(axis=1, keepdims=True), 1e-300)
    Q = -float(np.sum(Nku * np.log(np.maximum(p, 1e-300))))
    bar = np.einsum("ks,ksr->kr", p, X, optimize=True)
    grad = W @ bar - obs
    return Q, grad


def negQ_and_grad_fast(
    beta: np.ndarray,
    X: np.ndarray,
    offset: np.ndarray,
    Nku: np.ndarray,
    W: np.ndarray,
    obs: np.ndarray,
    use_numba: bool = True,
) -> tuple[float, np.ndarray]:
    beta = np.ascontiguousarray(beta, dtype=np.float64)
    X = np.ascontiguousarray(X, dtype=np.float64)
    offset = np.ascontiguousarray(offset, dtype=np.float64)
    Nku = np.ascontiguousarray(Nku, dtype=np.float64)
    W = np.ascontiguousarray(W, dtype=np.float64)
    obs = np.ascontiguousarray(obs, dtype=np.float64)

    if use_numba and _HAS_NUMBA:
        return _negQ_grad_Nku(X, offset, beta, Nku, W, obs)
    return negQ_and_grad_numpy(X, offset, beta, Nku, W, obs)


def negQ_and_grad_from_eta_jac_Nku(
    eta: np.ndarray,
    jac: np.ndarray,
    Nku: np.ndarray,
    W: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Q/grad from η and ∂η/∂β with aggregated Nku (no P loop)."""
    eta = np.clip(eta, -75.0, 75.0)
    eta = eta - eta.max(axis=1, keepdims=True)
    exp_eta = np.exp(eta)
    p = exp_eta / np.maximum(exp_eta.sum(axis=1, keepdims=True), 1e-300)
    Q = -float(np.sum(Nku * np.log(np.maximum(p, 1e-300))))
    bar = np.einsum("ks,ksr->kr", p, jac, optimize=True)
    # obs = einsum('ku,kur->r', Nku, jac)
    obs = np.einsum("ku,kur->r", Nku, jac, optimize=True)
    grad = W @ bar - obs
    return Q, grad


def negQ_grad_hess_numpy(
    X: np.ndarray,
    offset: np.ndarray,
    beta: np.ndarray,
    Nku: np.ndarray,
    W: np.ndarray,
    obs: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Expected complete-data -Q, ∇(-Q), ∇²(-Q) for linear η = offset + Xβ.

    Multinomial logit at GH node k with weights W_k = ∑_u N_{ku}:
        ∇(-Q) = ∑_k W_k E_k[X] − ∑_{k,u} N_{ku} X_{ku}
        ∇²(-Q) = ∑_k W_k Cov_k(X)
    where Cov_k(X) = E_k[XXᵀ] − E_k[X]E_k[X]ᵀ under p_k = softmax(η_k).
    (Observed = expected information for MNL; independent of realized u.)
    """
    eta = offset + X @ beta
    eta = np.clip(eta, -75.0, 75.0)
    eta = eta - eta.max(axis=1, keepdims=True)
    exp_eta = np.exp(eta)
    p = exp_eta / np.maximum(exp_eta.sum(axis=1, keepdims=True), 1e-300)
    Q = -float(np.sum(Nku * np.log(np.maximum(p, 1e-300))))
    bar = np.einsum("ks,ksr->kr", p, X, optimize=True)
    grad = W @ bar - obs
    Xp = np.einsum("ku,kur,kus->krs", p, X, X, optimize=True)
    ee = np.einsum("kr,ks->krs", bar, bar, optimize=True)
    H = np.einsum("k,krs->rs", W, Xp - ee, optimize=True)
    H = 0.5 * (H + H.T)
    return Q, grad, H


if _HAS_NUMBA:

    @njit(cache=True, fastmath=True)
    def _negQ_grad_hess_Nku(X, offset, beta, Nku, W, obs):
        K, S, R = X.shape
        p = np.empty((K, S), dtype=np.float64)
        bar = np.zeros((K, R), dtype=np.float64)
        grad = np.zeros(R, dtype=np.float64)
        H = np.zeros((R, R), dtype=np.float64)
        Q = 0.0

        for k in range(K):
            vmax = -1e300
            for s in range(S):
                acc = offset[k, s]
                for r in range(R):
                    acc += X[k, s, r] * beta[r]
                if acc > 75.0:
                    acc = 75.0
                elif acc < -75.0:
                    acc = -75.0
                p[k, s] = acc
                if acc > vmax:
                    vmax = acc
            denom = 0.0
            for s in range(S):
                e = np.exp(p[k, s] - vmax)
                p[k, s] = e
                denom += e
            if denom < 1e-300:
                denom = 1e-300
            inv = 1.0 / denom
            for s in range(S):
                p[k, s] *= inv
                n = Nku[k, s]
                if n != 0.0:
                    pj = p[k, s]
                    if pj < 1e-300:
                        pj = 1e-300
                    Q -= n * np.log(pj)
            for r in range(R):
                acc = 0.0
                for s in range(S):
                    acc += p[k, s] * X[k, s, r]
                bar[k, r] = acc
            wk = W[k]
            for r in range(R):
                grad[r] += wk * bar[k, r]
            # Cov contribution
            for r in range(R):
                for c in range(r, R):
                    acc = 0.0
                    for s in range(S):
                        acc += p[k, s] * X[k, s, r] * X[k, s, c]
                    acc -= bar[k, r] * bar[k, c]
                    acc *= wk
                    H[r, c] += acc
                    if c != r:
                        H[c, r] += acc
        for r in range(R):
            grad[r] -= obs[r]
        return Q, grad, H

else:  # pragma: no cover
    _negQ_grad_hess_Nku = None


def negQ_grad_hess_fast(
    beta: np.ndarray,
    X: np.ndarray,
    offset: np.ndarray,
    Nku: np.ndarray,
    W: np.ndarray,
    obs: np.ndarray,
    use_numba: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    beta = np.ascontiguousarray(beta, dtype=np.float64)
    X = np.ascontiguousarray(X, dtype=np.float64)
    offset = np.ascontiguousarray(offset, dtype=np.float64)
    Nku = np.ascontiguousarray(Nku, dtype=np.float64)
    W = np.ascontiguousarray(W, dtype=np.float64)
    obs = np.ascontiguousarray(obs, dtype=np.float64)
    if use_numba and _HAS_NUMBA:
        return _negQ_grad_hess_Nku(X, offset, beta, Nku, W, obs)
    return negQ_grad_hess_numpy(X, offset, beta, Nku, W, obs)


def warmup(X_shape=(441, 8, 20)) -> None:
    if not _HAS_NUMBA:
        return
    K, S, R = X_shape
    X = np.zeros((K, S, R), dtype=np.float64)
    offset = np.zeros((K, S), dtype=np.float64)
    beta = np.zeros(R, dtype=np.float64)
    Nku = np.zeros((K, S), dtype=np.float64)
    W = np.ones(K, dtype=np.float64)
    obs = np.zeros(R, dtype=np.float64)
    _negQ_grad_Nku(X, offset, beta, Nku, W, obs)
    if _negQ_grad_hess_Nku is not None:
        _negQ_grad_hess_Nku(X, offset, beta, Nku, W, obs)
