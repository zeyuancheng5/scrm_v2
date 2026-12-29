"""Free parameters for SCRM-r: b sum-zero + monotone sum-zero A/R via nonnegative increments."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from estimators.scrm_r.reparam import FreeMap
from estimators.scrm_r.spec import ItemModelSpec


def embed_monotone_sumzero(deltas: np.ndarray) -> np.ndarray:
    """
    Map nonnegative increments u (length K-1) to monotone levels A (length K)
    with sum(A)=0.

    Construction: A[0] = -sum_{j} (K-j)*u_j / K; A[j]=A[j-1]+u_{j-1}.
    This is the SCRM-r/SCRM-h native parameterization (not legacy a/ρ gap coords).
    """
    d = np.asarray(deltas, dtype=np.float64).ravel()
    K = int(d.size) + 1
    if K < 2:
        return np.zeros(0, dtype=np.float64)
    weights = np.arange(K - 1, 0, -1, dtype=np.float64)
    A = np.zeros(K, dtype=np.float64)
    A[0] = -float(np.dot(weights, d)) / K
    for j in range(1, K):
        A[j] = A[j - 1] + d[j - 1]
    return A


def jacobian_monotone_sumzero(K: int) -> np.ndarray:
    n = K - 1
    J = np.zeros((K, n), dtype=np.float64)
    weights = np.arange(K - 1, 0, -1, dtype=np.float64)
    J[0, :] = -weights / K
    for j in range(1, K):
        J[j, :] = J[j - 1, :]
        J[j, j - 1] += 1.0
    return J


def extract_deltas(A: np.ndarray) -> np.ndarray:
    """Nonnegative increments u such that embed_monotone_sumzero(u) ≈ A (if A monotone)."""
    A = np.asarray(A, dtype=np.float64).ravel()
    if A.size < 2:
        return np.zeros(0, dtype=np.float64)
    return np.maximum(np.diff(A), 0.0)


def constant_increments(n_increments: int, value: float) -> np.ndarray:
    """Fixed positive increments for EM cold start (length n_levels - 1)."""
    n = int(n_increments)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    return np.full(n, float(value), dtype=np.float64)


def sample_increments(
    rng: np.random.Generator,
    n_increments: int,
    lo: float,
    hi: float,
) -> np.ndarray:
    """i.i.d. U(lo, hi) increments for DGP / random restarts."""
    n = int(n_increments)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    return rng.uniform(float(lo), float(hi), size=n)


def monotone_sumzero_from_increments(increments: np.ndarray) -> np.ndarray:
    """Embed increment vector u → monotone sum-zero level vector A or R."""
    return embed_monotone_sumzero(increments)


def sample_monotone_sumzero(
    rng: np.random.Generator,
    n_levels: int,
    lo: float,
    hi: float,
) -> np.ndarray:
    """Draw a random monotone sum-zero channel (A_s or R_r) for simulation."""
    return monotone_sumzero_from_increments(
        sample_increments(rng, max(int(n_levels) - 1, 0), lo, hi)
    )


def init_monotone_sumzero_channel(n_levels: int, increment: float) -> np.ndarray:
    """Default EM start: equal positive increments → non-flat monotone sum-zero curve."""
    return monotone_sumzero_from_increments(
        constant_increments(max(int(n_levels) - 1, 0), increment)
    )


def build_b_sumzero_map(S: int) -> FreeMap:
    S = int(S)
    if S < 2:
        return FreeMap(
            n_full=max(S, 0),
            free_idx=np.zeros(0, dtype=np.int64),
            fixed_idx=np.zeros(0, dtype=np.int64),
            fixed_val=np.zeros(0, dtype=np.float64),
            sumzero=[],
        )
    keep = np.arange(S - 1, dtype=np.int64)
    drop = S - 1
    return FreeMap(
        n_full=S,
        free_idx=keep,
        fixed_idx=np.zeros(0, dtype=np.int64),
        fixed_val=np.zeros(0, dtype=np.float64),
        sumzero=[(keep, drop)],
    )


@dataclass
class ARFreeMap:
    """u = [u_b, u_A, u_R] → full β with b,A,R sum-zero and monotone A,R."""

    n_full: int
    b_map: FreeMap
    b_slice: slice
    A_slice: slice
    R_slice: slice
    n_a: int
    n_r: int
    Ja: np.ndarray
    Jr: np.ndarray

    @property
    def n_free(self) -> int:
        return int(self.b_map.free_idx.size) + max(self.n_a - 1, 0) + max(self.n_r - 1, 0)

    @property
    def free_idx(self) -> np.ndarray:
        return np.arange(self.n_free, dtype=np.int64)

    def embed(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64).ravel()
        nb = self.b_map.free_idx.size
        na = max(self.n_a - 1, 0)
        nr = max(self.n_r - 1, 0)
        u_b, u_A, u_R = u[:nb], u[nb : nb + na], u[nb + na : nb + na + nr]
        beta = np.zeros(self.n_full, dtype=np.float64)
        beta[self.b_slice] = self.b_map.embed(u_b)
        if self.n_a > 0:
            beta[self.A_slice] = embed_monotone_sumzero(u_A)
        if self.n_r > 0:
            beta[self.R_slice] = embed_monotone_sumzero(u_R)
        return beta

    def extract(self, beta: np.ndarray) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64).ravel()
        parts = [self.b_map.extract(beta[self.b_slice])]
        if self.n_a > 0:
            a_differences = np.diff(beta[self.A_slice])
            if getattr(self, "a_signed_indices", ()):
                parts.append(a_differences)
            else:
                parts.append(np.maximum(a_differences, 0.0))
        if self.n_r > 0:
            r_differences = np.diff(beta[self.R_slice])
            if getattr(self, "r_signed_indices", ()):
                parts.append(r_differences)
            else:
                parts.append(np.maximum(r_differences, 0.0))
        return np.concatenate(parts)

    def chain_grad(self, g_full: np.ndarray, u: np.ndarray) -> np.ndarray:
        g = np.asarray(g_full, dtype=np.float64).ravel()
        g_b = self.b_map.chain_grad(g[self.b_slice])
        out = [g_b]
        if self.n_a > 1:
            out.append(self.Ja.T @ g[self.A_slice])
        if self.n_r > 1:
            out.append(self.Jr.T @ g[self.R_slice])
        return np.concatenate(out)


def build_freemap_ar(spec: ItemModelSpec) -> ARFreeMap:
    n_a = int(spec.n_a)
    n_r = int(spec.n_r)
    fmap = ARFreeMap(
        n_full=int(spec.n_params),
        b_map=build_b_sumzero_map(int(spec.S)),
        b_slice=spec.b_slice,
        A_slice=spec.A_slice,
        R_slice=spec.R_slice,
        n_a=n_a,
        n_r=n_r,
        Ja=jacobian_monotone_sumzero(n_a) if n_a >= 2 else np.zeros((0, 0)),
        Jr=jacobian_monotone_sumzero(n_r) if n_r >= 2 else np.zeros((0, 0)),
    )
    fmap.r_signed_indices = tuple(
        int(index) for index in getattr(spec, "r_unrestricted_increment_indices", ())
    )
    fmap.a_signed_indices = tuple(
        int(index) for index in getattr(spec, "s_unrestricted_increment_indices", ())
    )
    return fmap


def free_bounds_ar(spec: ItemModelSpec, fmap: ARFreeMap) -> List[Tuple[float | None, float | None]]:
    nb = fmap.b_map.free_idx.size
    na = max(spec.n_a - 1, 0)
    nr = max(spec.n_r - 1, 0)
    lo = (0.0, None)
    signed_a = set(int(index) for index in getattr(fmap, "a_signed_indices", ()))
    signed_r = set(int(index) for index in getattr(fmap, "r_signed_indices", ()))
    a_bounds = [(None, None) if index in signed_a else lo for index in range(na)]
    r_bounds = [(None, None) if index in signed_r else lo for index in range(nr)]
    return [(None, None)] * nb + a_bounds + r_bounds


def free_bounds_ar_r_soft(spec: ItemModelSpec, fmap: ARFreeMap) -> List[Tuple[float | None, float | None]]:
    """A increments ≥0; R increments free (hinge-square MAP on u_R<0)."""
    nb = fmap.b_map.free_idx.size
    na = max(spec.n_a - 1, 0)
    nr = max(spec.n_r - 1, 0)
    lo_mono = (0.0, None)
    lo_free = (None, None)
    signed_a = set(int(index) for index in getattr(fmap, "a_signed_indices", ()))
    a_bounds = [lo_free if index in signed_a else lo_mono for index in range(na)]
    return [(None, None)] * nb + a_bounds + [lo_free] * nr


def hinge_square_r_penalty(u_R: np.ndarray, lam: float) -> Tuple[float, np.ndarray]:
    """Penalty λ Σ_j [min(0,u_j)]² and gradient w.r.t. u_R."""
    u_R = np.asarray(u_R, dtype=np.float64).ravel()
    lam = float(lam)
    if lam <= 0.0 or u_R.size == 0:
        return 0.0, np.zeros(u_R.shape, dtype=np.float64)
    neg = u_R < 0.0
    pen = float(lam * np.dot(u_R[neg], u_R[neg]))
    grad = np.zeros_like(u_R)
    grad[neg] = 2.0 * lam * u_R[neg]
    return pen, grad


def r_soft_lambda_eff(spec: ItemModelSpec, weight_sum: float) -> float:
    """Effective λ; default scales as λ₀·(∑w)/(M_r−1)."""
    lam0 = float(getattr(spec, "r_soft_lambda", 0.0))
    if lam0 <= 0.0:
        return 0.0
    if not bool(getattr(spec, "r_soft_scale_by_P", True)):
        return lam0
    nr = max(int(getattr(spec, "n_r", 0)) - 1, 0)
    if nr <= 0:
        return 0.0
    return lam0 * float(weight_sum) / nr


def hinge_penalty_on_u(
    u: np.ndarray, fmap: ARFreeMap, spec: ItemModelSpec, weight_sum: float
) -> Tuple[float, np.ndarray]:
    lam = r_soft_lambda_eff(spec, weight_sum)
    u = np.asarray(u, dtype=np.float64).ravel()
    if lam <= 0.0:
        return 0.0, np.zeros_like(u)
    nb = fmap.b_map.free_idx.size
    na = max(fmap.n_a - 1, 0)
    nr = max(fmap.n_r - 1, 0)
    if nr <= 0:
        return 0.0, np.zeros_like(u)
    pen, g_R = hinge_square_r_penalty(u[nb + na : nb + na + nr], lam)
    g_u = np.zeros_like(u)
    g_u[nb + na : nb + na + nr] = g_R
    return pen, g_u
