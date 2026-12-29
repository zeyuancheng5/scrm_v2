"""Forward distribution on (s,h) grid for SCRM-rTree sequential walk."""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

try:
    from numba import njit

    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _HAS_NUMBA = False


def _sigmoid(x: float) -> float:
    if x > 35.0:
        return 1.0
    if x < -35.0:
        return 0.0
    return 1.0 / (1.0 + np.exp(-x))


def tree_state_probs(
    m: int,
    n: int,
    A: np.ndarray,
    R: np.ndarray,
    r_levels: np.ndarray,
    gamma: float,
    theta: float,
) -> np.ndarray:
    """Pure-Python forward; returns stop mass grid (n+1, m+1)."""
    m = int(m)
    n = int(n)
    distractor = n - m
    A = np.asarray(A, dtype=np.float64).ravel()
    R = np.asarray(R, dtype=np.float64).ravel()
    r_levels = np.asarray(r_levels, dtype=np.int64).ravel()

    cont = np.zeros((n + 1, m + 1), dtype=np.float64)
    stop = np.zeros((n + 1, m + 1), dtype=np.float64)
    cont[0, 0] = 1.0

    for s in range(n + 1):
        h_lo = max(0, s - distractor)
        h_hi = min(m, s)
        for h in range(h_lo, h_hi + 1):
            mass = cont[s, h]
            if mass <= 0.0:
                continue

            if s == 0:
                p_stop = 0.0
            elif s == n:
                stop[s, h] += mass
                continue
            else:
                p_stop = _sigmoid(-A[s - 1] * gamma)
                stop[s, h] += mass * p_stop

            mass_cont = mass * (1.0 - p_stop)
            if mass_cont <= 0.0:
                continue

            rk = int(np.searchsorted(r_levels, 2 * h - s))
            n_cr = m - h
            n_di = distractor - (s - h)
            if n_cr > 0 and n_di > 0:
                p_plus = _sigmoid(R[rk] * theta)
                cont[s + 1, h + 1] += mass_cont * p_plus
                cont[s + 1, h] += mass_cont * (1.0 - p_plus)
            elif n_cr > 0:
                cont[s + 1, h + 1] += mass_cont
            elif n_di > 0:
                cont[s + 1, h] += mass_cont

    return stop


def tree_probs_for_states(
    m: int,
    n: int,
    A: np.ndarray,
    R: np.ndarray,
    r_levels: np.ndarray,
    gamma: float,
    theta: float,
    states: Sequence[Tuple[int, int]],
) -> np.ndarray:
    stop = tree_state_probs(m, n, A, R, r_levels, gamma, theta)
    out = np.zeros(len(states), dtype=np.float64)
    for j, (s, h) in enumerate(states):
        out[j] = stop[s, h]
    total = out.sum()
    if total > 0.0:
        out /= total
    else:
        out[:] = 1.0 / max(len(out), 1)
    return out


if _HAS_NUMBA:

    @njit(cache=True)
    def _forward_one_sens(
        m: int,
        n: int,
        na: int,
        nr: int,
        A: np.ndarray,
        R: np.ndarray,
        r_lookup: np.ndarray,
        gamma: float,
        theta: float,
    ):
        distractor = n - m
        npar = na + nr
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

                p_stop = 0.0
                dp_stop = np.zeros(npar, dtype=np.float64)
                if s == 0:
                    p_stop = 0.0
                elif s == n:
                    stop[s, h] += mass
                    for p in range(npar):
                        d_stop[s, h, p] += d_cont[s, h, p]
                    continue
                else:
                    logit_stop = -A[s - 1] * gamma
                    if logit_stop > 35.0:
                        p_stop = 1.0
                        dp_a = 0.0
                    elif logit_stop < -35.0:
                        p_stop = 0.0
                        dp_a = 0.0
                    else:
                        e_stop = np.exp(-logit_stop)
                        p_stop = 1.0 / (1.0 + e_stop)
                        dp = p_stop * (1.0 - p_stop)
                        dp_a = -gamma * dp
                    dp_stop[s - 1] = dp_a
                    stop[s, h] += mass * p_stop
                    for p in range(npar):
                        d_stop[s, h, p] += mass * dp_stop[p] + d_cont[s, h, p] * p_stop

                mass_cont = mass * (1.0 - p_stop)
                if mass_cont <= 0.0:
                    continue

                d_mass_cont = np.zeros(npar, dtype=np.float64)
                for p in range(npar):
                    d_mass_cont[p] = d_cont[s, h, p] * (1.0 - p_stop) - mass * dp_stop[p]

                rk = r_lookup[s, h]
                n_cr = m - h
                n_di = distractor - (s - h)
                if n_cr > 0 and n_di > 0:
                    logit_plus = R[rk] * theta
                    if logit_plus > 35.0:
                        p_plus = 1.0
                        dp_r = 0.0
                    elif logit_plus < -35.0:
                        p_plus = 0.0
                        dp_r = 0.0
                    else:
                        e_plus = np.exp(-logit_plus)
                        p_plus = 1.0 / (1.0 + e_plus)
                        dp = p_plus * (1.0 - p_plus)
                        dp_r = theta * dp
                    dp_plus = np.zeros(npar, dtype=np.float64)
                    dp_plus[na + rk] = dp_r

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
        nr: int,
        A: np.ndarray,
        R: np.ndarray,
        r_lookup: np.ndarray,
        state_s: np.ndarray,
        state_h: np.ndarray,
        gamma: float,
        theta: float,
    ):
        stop, d_stop = _forward_one_sens(m, n, na, nr, A, R, r_lookup, gamma, theta)
        S = state_s.shape[0]
        npar = na + nr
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
        nr: int,
        A: np.ndarray,
        R: np.ndarray,
        r_lookup: np.ndarray,
        state_s: np.ndarray,
        state_h: np.ndarray,
        gamma: np.ndarray,
        theta: np.ndarray,
    ):
        K = gamma.shape[0]
        S = state_s.shape[0]
        npar = na + nr
        logp = np.zeros((K, S), dtype=np.float64)
        jac = np.zeros((K, S, npar), dtype=np.float64)
        for k in range(K):
            lp, jc = _logp_jac_one(
                m, n, na, nr, A, R, r_lookup, state_s, state_h, gamma[k], theta[k]
            )
            for j in range(S):
                logp[k, j] = lp[j]
                for p in range(npar):
                    jac[k, j, p] = jc[j, p]
        return logp, jac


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


def tree_log_probs_jac_batch(
    m: int,
    n: int,
    A: np.ndarray,
    R: np.ndarray,
    r_levels: np.ndarray,
    r_lookup: np.ndarray,
    state_s: np.ndarray,
    state_h: np.ndarray,
    gamma: np.ndarray,
    theta: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    A = np.ascontiguousarray(A, dtype=np.float64)
    R = np.ascontiguousarray(R, dtype=np.float64)
    gamma = np.ascontiguousarray(gamma, dtype=np.float64)
    theta = np.ascontiguousarray(theta, dtype=np.float64)
    na, nr = A.size, R.size
    if _HAS_NUMBA:
        return _logp_jac_batch(
            int(m), int(n), int(na), int(nr), A, R, r_lookup, state_s, state_h, gamma, theta
        )
    K = gamma.shape[0]
    S = state_s.shape[0]
    npar = na + nr
    logp = np.zeros((K, S), dtype=np.float64)
    jac = np.zeros((K, S, npar), dtype=np.float64)
    states = list(zip(state_s.tolist(), state_h.tolist()))
    beta = np.concatenate([A, R])
    eps = 1e-5
    for k in range(K):
        p0 = tree_probs_for_states(m, n, A, R, r_levels, float(gamma[k]), float(theta[k]), states)
        logp[k] = np.log(np.maximum(p0, 1e-300))
        for r in range(npar):
            bp = beta.copy()
            bm = beta.copy()
            bp[r] += eps
            bm[r] -= eps
            pp = tree_probs_for_states(
                m, n, bp[:na], bp[na:], r_levels, float(gamma[k]), float(theta[k]), states
            )
            pm = tree_probs_for_states(
                m, n, bm[:na], bm[na:], r_levels, float(gamma[k]), float(theta[k]), states
            )
            jac[k, :, r] = (np.log(np.maximum(pp, 1e-300)) - np.log(np.maximum(pm, 1e-300))) / (2 * eps)
    return logp, jac


def tree_log_probs_batch(
    m: int,
    n: int,
    A: np.ndarray,
    R: np.ndarray,
    r_levels: np.ndarray,
    gamma: np.ndarray,
    theta: np.ndarray,
    states: Sequence[Tuple[int, int]],
) -> np.ndarray:
    state_s = np.fromiter((st[0] for st in states), dtype=np.int64, count=len(states))
    state_h = np.fromiter((st[1] for st in states), dtype=np.int64, count=len(states))
    r_lookup = build_r_lookup(m, n, r_levels)
    logp, _ = tree_log_probs_jac_batch(
        m, n, A, R, r_levels, r_lookup, state_s, state_h, gamma, theta
    )
    return logp
