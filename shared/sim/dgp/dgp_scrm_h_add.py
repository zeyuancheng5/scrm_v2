"""SCRM-h (Add) DGP — legacy misspecification truth for pilot scripts."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from estimators.scrm_h.fisher import item_probs as item_probs_l2
from estimators.scrm_h.models import AddSpec
from sim.dgp.dgp_scrm_r import draw_person_traits


def make_scrm_h_add_specs(
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
) -> List[AddSpec]:
    return [
        AddSpec(int(m), int(n), list(states))
        for m, n, states in zip(m_design, n_design, state_design)
    ]


def draw_scrm_h_add_beta(spec: AddSpec, rng: np.random.Generator) -> np.ndarray:
    beta = np.zeros(spec.n_params, dtype=np.float64)
    b = rng.normal(0.0, 1.0, size=spec.S)
    b = (b - b.mean()) * float(rng.uniform(0.5, 1.5))
    beta[spec.b_slice] = b
    a = np.zeros(spec.n, dtype=np.float64)
    if spec.n > 1:
        a[1:] = rng.uniform(0.3, 1.2, size=spec.n - 1)
    beta[spec.a_slice] = a
    c = np.zeros(spec.m + 1, dtype=np.float64)
    if spec.m >= 1:
        c[1:] = rng.uniform(0.3, 1.2, size=spec.m)
    beta[spec.c_slice] = c
    return beta


def simulate_scrm_h(
    P: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    seed: int,
    *,
    rho: float = 0.0,
) -> Dict:
    rng = np.random.default_rng(seed)
    specs = make_scrm_h_add_specs(m_design, n_design, state_design)
    params = [draw_scrm_h_add_beta(sp, rng) for sp in specs]
    gamma, theta = draw_person_traits(P, rho, rng)
    N = len(m_design)
    response_index = np.zeros((P, N), dtype=np.int64)
    for i, sp in enumerate(specs):
        Pmat = item_probs_l2(sp, params[i], gamma, theta)
        for j in range(P):
            response_index[j, i] = int(rng.choice(sp.S, p=Pmat[j]))
    return {
        "P": P,
        "N": N,
        "m_design": list(m_design),
        "n_design": list(n_design),
        "state_design": list(state_design),
        "specs": specs,
        "params": params,
        "gamma": gamma,
        "theta": theta,
        "rho": float(rho),
        "response_index": response_index,
        "seed": seed,
        "dgp": "SCRM-h_Add",
    }
