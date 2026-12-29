"""Simple 1D NRM DGP on combinatorial state indices (for S2 pilot)."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def _softmax_rows(eta: np.ndarray) -> np.ndarray:
    eta = np.clip(eta, -75.0, 75.0)
    eta = eta - eta.max(axis=1, keepdims=True)
    e = np.exp(eta)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-300)


def simulate_nrm_fixed_params(
    P: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    item_coef: Sequence[Dict],
    seed: int,
) -> Dict:
    """
    NRM with fixed mirt nominal item parameters (ak, d per category).

    Matches mirt ``itemtype='nominal'``: P(k|θ) ∝ exp(d_k + ak_k θ).
    """
    rng = np.random.default_rng(seed)
    N = len(m_design)
    if len(item_coef) != N:
        raise ValueError(f"item_coef length {len(item_coef)} != N={N}")
    theta = rng.normal(0.0, 1.0, size=P)
    response_index = np.zeros((P, N), dtype=np.int64)
    params_out: List[Dict] = []
    for i in range(N):
        ak = np.asarray(item_coef[i]["ak"], dtype=np.float64)
        d = np.asarray(item_coef[i]["d"], dtype=np.float64)
        if ak.shape != d.shape:
            raise ValueError(f"item {i}: ak/d shape mismatch")
        S = len(state_design[i])
        if len(ak) != S:
            raise ValueError(f"item {i}: coef n_cat={len(ak)} != design S={S}")
        eta = d[None, :] + theta[:, None] * ak[None, :]
        Pmat = _softmax_rows(eta)
        for j in range(P):
            response_index[j, i] = int(rng.choice(S, p=Pmat[j]))
        params_out.append({"ak": ak, "d": d})
    return {
        "P": P,
        "N": N,
        "m_design": list(m_design),
        "n_design": list(n_design),
        "state_design": list(state_design),
        "theta": theta,
        "params": params_out,
        "response_index": response_index,
        "seed": seed,
        "dgp": "NRM",
    }


def simulate_nrm(
    P: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    seed: int,
) -> Dict:
    """
    Per item: η_{ju} = d_u + a_u θ_j, with Σ d = 0, a centered (NRM-style).
    States are the combinatorial (s,h) categories.
    """
    rng = np.random.default_rng(seed)
    N = len(m_design)
    theta = rng.normal(0.0, 1.0, size=P)
    response_index = np.zeros((P, N), dtype=np.int64)
    item_params = []
    for i in range(N):
        S = len(state_design[i])
        d = rng.normal(0.0, 1.0, size=S)
        d = (d - d.mean()) * float(rng.uniform(0.5, 3.0))
        a = rng.normal(0.0, 1.0, size=S)
        a = a - a.mean()
        a = a * float(rng.uniform(0.4, 1.2))
        eta = d[None, :] + theta[:, None] * a[None, :]
        Pmat = _softmax_rows(eta)
        for j in range(P):
            response_index[j, i] = int(rng.choice(S, p=Pmat[j]))
        item_params.append({"d": d, "a": a})
    return {
        "P": P,
        "N": N,
        "m_design": list(m_design),
        "n_design": list(n_design),
        "state_design": list(state_design),
        "theta": theta,
        "params": item_params,
        "response_index": response_index,
        "seed": seed,
        "dgp": "NRM",
    }
