"""Empirical-calibrated DGP helpers (Study 3)."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from estimators.scrm_r.fisher import item_probs
from sim.dgp.dgp_scrm_h import item_probs_scrm_h
from sim.dgp.dgp_scrm_r import draw_person_traits


def simulate_scrm_rar_fixed_params(
    P: int,
    specs,
    params: List[np.ndarray],
    state_design: Sequence,
    m_design: Sequence[int],
    n_design: Sequence[int],
    seed: int,
    rho: float = 0.0,
) -> Dict:
    rng = np.random.default_rng(seed)
    gamma, theta = draw_person_traits(P, rho, rng)
    N = len(specs)
    ri = np.zeros((P, N), dtype=np.int64)
    for i, sp in enumerate(specs):
        Pmat = item_probs(sp, params[i], gamma, theta)
        for j in range(P):
            ri[j, i] = int(rng.choice(sp.S, p=Pmat[j]))
    return {
        "response_index": ri,
        "gamma": gamma,
        "theta": theta,
        "specs": specs,
        "params": params,
        "m_design": list(m_design),
        "n_design": list(n_design),
        "state_design": list(state_design),
        "P": P,
        "N": N,
        "dgp": "SCRM-r_empcal",
        "seed": seed,
    }


def simulate_scrm_h_fixed_params(
    P: int,
    specs,
    params: List[np.ndarray],
    state_design: Sequence,
    m_design: Sequence[int],
    n_design: Sequence[int],
    seed: int,
    rho: float = 0.0,
) -> Dict:
    rng = np.random.default_rng(seed)
    gamma, theta = draw_person_traits(P, rho, rng)
    N = len(specs)
    ri = np.zeros((P, N), dtype=np.int64)
    for i, sp in enumerate(specs):
        Pmat = item_probs_scrm_h(sp, params[i], gamma, theta)
        for j in range(P):
            ri[j, i] = int(rng.choice(sp.S, p=Pmat[j]))
    return {
        "response_index": ri,
        "gamma": gamma,
        "theta": theta,
        "specs": specs,
        "params": params,
        "m_design": list(m_design),
        "n_design": list(n_design),
        "state_design": list(state_design),
        "P": P,
        "N": N,
        "dgp": "SCRM-h_empcal",
        "seed": seed,
    }


# Legacy aliases
simulate_scrm_r_fixed_params = simulate_scrm_rar_fixed_params
simulate_scrm_h_fixed_params = simulate_scrm_h_fixed_params
