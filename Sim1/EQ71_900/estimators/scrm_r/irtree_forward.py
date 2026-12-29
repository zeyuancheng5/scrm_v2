"""IRTree forward: path-product semantics via forward accumulation."""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

try:
    from numba import njit

    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _HAS_NUMBA = False


def build_r_lookup(m: int, n: int, r_levels: np.ndarray) -> np.ndarray:
    distractor = n - m
    r_levels = np.asarray(r_levels, dtype=np.int64).ravel()
    out = np.full((n + 1, m + 1), -1, dtype=np.int64)
    for s in range(n):
        h_lo = max(0, s - distractor)
        h_hi = min(m, s)
        for h in range(h_lo, h_hi + 1):
            out[s, h] = int(np.searchsorted(r_levels, 2 * h - s))
    return out


if _HAS_NUMBA:

    @njit(cache=True)
    def _forward_one_sens(
        m: int,
        n: int,
        na: int,
        nw: int,
        nr: int,
        A: np.ndarray,
        W: np.ndarray,
        R: np.ndarray,
        r_lookup: np.ndarray,
        gamma: float,
        theta: float,
    ):
        """Continue logit = A_s γ + W_s θ; plus logit = R_r θ."""
        distractor = n - m
        npar = na + nw + nr
        cont = np.zeros((n + 1, m + 1), dtype=np.float64)
        stop = np.zeros((n + 1, m + 1), dtype=np.float64)
        d_cont = np.zeros((n + 1, m + 1, npar), dtype=np.float64)
        d_stop = np.zeros((n + 1, m + 1, npar), dtype=np.float64)
        cont[0, 0] = 1.0

        for s in range(n + 1):
            h_lo = 0
            if s - distractor > 0:
                h_lo = s - distractor
            h_hi = m
            if s < h_hi:
                h_hi = s
            for h in range(h_lo, h_hi + 1):
                mass = cont[s, h]
                if mass <= 0.0:
                    continue

                p_cont = 0.0
                dp_cont = np.zeros(npar, dtype=np.float64)
                if s == 0:
                    p_cont = 1.0
                elif s == n:
                    stop[s, h] += mass
                    for p in range(npar):
                        d_stop[s, h, p] += d_cont[s, h, p]
                    continue
                else:
                    logit_c = A[s - 1] * gamma + W[s - 1] * theta
                    if logit_c > 35.0:
                        p_cont = 1.0
                        dp_da = 0.0
                        dp_dw = 0.0
                    elif logit_c < -35.0:
                        p_cont = 0.0
                        dp_da = 0.0
                        dp_dw = 0.0
                    else:
                        e_c = np.exp(-logit_c)
                        p_cont = 1.0 / (1.0 + e_c)
                        dp = p_cont * (1.0 - p_cont)
                        dp_da = gamma * dp
                        dp_dw = theta * dp
                    dp_cont[s - 1] = dp_da
                    dp_cont[na + s - 1] = dp_dw
                    p_stop = 1.0 - p_cont
                    dp_stop = np.zeros(npar, dtype=np.float64)
                    for p in range(npar):
                        dp_stop[p] = -dp_cont[p]
                    stop[s, h] += mass * p_stop
                    for p in range(npar):
                        d_stop[s, h, p] += mass * dp_stop[p] + d_cont[s, h, p] * p_stop

                mass_cont = mass * p_cont
                if mass_cont <= 0.0:
                    continue

                d_mass_cont = np.zeros(npar, dtype=np.float64)
                for p in range(npar):
                    d_mass_cont[p] = d_cont[s, h, p] * p_cont + mass * dp_cont[p]

                rk = r_lookup[s, h]
                n_cr = m - h
                n_di = distractor - (s - h)
                r_off = na + nw
                if n_cr > 0 and n_di > 0:
                    logit_p = R[rk] * theta
                    if logit_p > 35.0:
                        p_plus = 1.0
                        dp_r = 0.0
                    elif logit_p < -35.0:
                        p_plus = 0.0
                        dp_r = 0.0
                    else:
                        e_p = np.exp(-logit_p)
                        p_plus = 1.0 / (1.0 + e_p)
                        dp = p_plus * (1.0 - p_plus)
                        dp_r = theta * dp
                    dp_plus = np.zeros(npar, dtype=np.float64)
                    dp_plus[r_off + rk] = dp_r

                    cont[s + 1, h + 1] += mass_cont * p_plus
                    cont[s + 1, h] += mass_cont * (1.0 - p_plus)
                    for p in range(npar):
                        d_cont[s + 1, h + 1, p] += mass_cont * dp_plus[p] + d_mass_cont[p] * p_plus
                        d_cont[s + 1, h, p] += -mass_cont * dp_plus[p] + d_mass_cont[p] * (1.0 - p_plus)
                elif n_cr > 0:
                    cont[s + 1, h + 1] += mass_cont
                    for p in range(npar):
                        d_cont[s + 1, h + 1, p] += d_mass_cont[p]
                elif n_di > 0:
                    cont[s + 1, h] += mass_cont
                    for p in range(npar):
                        d_cont[s + 1, h, p] += d_mass_cont[p]

        return stop, d_stop

    @njit(cache=True)
    def _logp_jac_one(
        m: int,
        n: int,
        na: int,
        nw: int,
        nr: int,
        A: np.ndarray,
        W: np.ndarray,
        R: np.ndarray,
        r_lookup: np.ndarray,
        state_s: np.ndarray,
        state_h: np.ndarray,
        gamma: float,
        theta: float,
    ):
        stop, d_stop = _forward_one_sens(m, n, na, nw, nr, A, W, R, r_lookup, gamma, theta)
        S = state_s.shape[0]
        npar = na + nw + nr
        total = 0.0
        for j in range(S):
            total += stop[state_s[j], state_h[j]]
        if total <= 1e-300:
            total = 1.0
            inv_total = 1.0 / S
        else:
            inv_total = 1.0 / total

        logp = np.zeros(S, dtype=np.float64)
        jac = np.zeros((S, npar), dtype=np.float64)
        for j in range(S):
            sj = state_s[j]
            hj = state_h[j]
            su = stop[sj, hj]
            if su < 1e-300:
                su = 1e-300
            pu = su * inv_total
            if pu < 1e-300:
                pu = 1e-300
            logp[j] = np.log(pu)
            for p in range(npar):
                dZ = 0.0
                for v in range(S):
                    dZ += d_stop[state_s[v], state_h[v], p]
                jac[j, p] = d_stop[sj, hj, p] / su - dZ * inv_total
        return logp, jac

    @njit(cache=True)
    def _logp_jac_batch(
        m: int,
        n: int,
        na: int,
        nw: int,
        nr: int,
        A: np.ndarray,
        W: np.ndarray,
        R: np.ndarray,
        r_lookup: np.ndarray,
        state_s: np.ndarray,
        state_h: np.ndarray,
        gamma: np.ndarray,
        theta: np.ndarray,
    ):
        K = gamma.shape[0]
        S = state_s.shape[0]
        npar = na + nw + nr
        logp = np.zeros((K, S), dtype=np.float64)
        jac = np.zeros((K, S, npar), dtype=np.float64)
        for k in range(K):
            lp, jc = _logp_jac_one(
                m, n, na, nw, nr, A, W, R, r_lookup, state_s, state_h, gamma[k], theta[k]
            )
            for j in range(S):
                logp[k, j] = lp[j]
                for p in range(npar):
                    jac[k, j, p] = jc[j, p]
        return logp, jac


def irtree_log_probs_jac_batch(
    m: int,
    n: int,
    A: np.ndarray,
    W: np.ndarray,
    R: np.ndarray,
    r_levels: np.ndarray,
    r_lookup: np.ndarray,
    state_s: np.ndarray,
    state_h: np.ndarray,
    gamma: np.ndarray,
    theta: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    A = np.ascontiguousarray(A, dtype=np.float64)
    W = np.ascontiguousarray(W, dtype=np.float64)
    R = np.ascontiguousarray(R, dtype=np.float64)
    gamma = np.ascontiguousarray(gamma, dtype=np.float64)
    theta = np.ascontiguousarray(theta, dtype=np.float64)
    na, nw, nr = A.size, W.size, R.size
    if not _HAS_NUMBA:
        raise RuntimeError("IRTree requires numba")
    return _logp_jac_batch(
        int(m), int(n), int(na), int(nw), int(nr), A, W, R, r_lookup, state_s, state_h, gamma, theta
    )
