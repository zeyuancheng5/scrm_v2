"""Item-level channel attenuation for SCRM-r and SCRM-h simulation DGPs.

κ_s scales true A_s (γ via s); κ_r scales true R_r (θ via r).
For SCRM-h, κ_h scales true C_h (θ via h).
Final levels are {1.0, 0.5, 0.01}. Person layer rho is zero.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from estimators.scrm_r.fisher import item_probs
from estimators.scrm_r.models_ar import make_scrm_r_specs
from estimators.scrm_h.models_ar import make_scrm_h_specs
from sim.dgp.dgp_scrm_r import draw_person_traits
from sim.dgp.dgp_scrm_r_ar import draw_item_beta_ar
from sim.dgp.dgp_scrm_h import draw_item_beta_ar as draw_item_beta_h_ar
from sim.dgp.dgp_scrm_h import item_probs_scrm_h


def attenuate_channels(
    params: List[np.ndarray],
    specs: Sequence,
    kappa_s: float = 1.0,
    kappa_r: float = 1.0,
) -> List[np.ndarray]:
    """Scale A_s and R_r toward 0 (1 = full channel, 0 = no information)."""
    ks = float(np.clip(kappa_s, 0.0, 1.0))
    kr = float(np.clip(kappa_r, 0.0, 1.0))
    out: List[np.ndarray] = []
    for beta, sp in zip(params, specs):
        b = np.asarray(beta, dtype=np.float64).copy()
        if hasattr(sp, "A_slice"):
            b[sp.A_slice] *= ks
        if hasattr(sp, "R_slice"):
            b[sp.R_slice] *= kr
        out.append(b)
    return out


def attenuate_scrm_h_channels(
    params: List[np.ndarray],
    specs: Sequence,
    kappa_s: float = 1.0,
    kappa_h: float = 1.0,
) -> List[np.ndarray]:
    """Scale the SCRM-h A_s and C_h channels toward zero."""
    ks = float(np.clip(kappa_s, 0.0, 1.0))
    kh = float(np.clip(kappa_h, 0.0, 1.0))
    out: List[np.ndarray] = []
    for beta, spec in zip(params, specs):
        scaled = np.asarray(beta, dtype=np.float64).copy()
        scaled[spec.A_slice] *= ks
        scaled[spec.C_slice] *= kh
        out.append(scaled)
    return out


def simulate_scrm_r_channels(
    P: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    seed: int,
    *,
    kappa_s: float = 1.0,
    kappa_r: float = 1.0,
) -> Dict:
    """SCRM-r DGP with independent s- and r-channel strength."""
    rng = np.random.default_rng(seed)
    specs = make_scrm_r_specs(m_design, n_design, state_design)
    params_full = [draw_item_beta_ar(sp, rng) for sp in specs]
    params = attenuate_channels(params_full, specs, kappa_s, kappa_r)
    gamma, theta = draw_person_traits(P, 0.0, rng)
    N = len(m_design)
    response_index = np.zeros((P, N), dtype=np.int64)
    for i, sp in enumerate(specs):
        pmat = item_probs(sp, params[i], gamma, theta)
        for j in range(P):
            response_index[j, i] = int(rng.choice(sp.S, p=pmat[j]))
    return {
        "P": P,
        "N": N,
        "m_design": list(m_design),
        "n_design": list(n_design),
        "state_design": list(state_design),
        "specs": specs,
        "params": params,
        "params_full": params_full,
        "gamma": gamma,
        "theta": theta,
        "rho": 0.0,
        "kappa_s": float(kappa_s),
        "kappa_r": float(kappa_r),
        "response_index": response_index,
        "seed": seed,
        "dgp": "SCRM-r_channels",
    }


def simulate_scrm_h_channels(
    P: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    seed: int,
    *,
    kappa_s: float = 1.0,
    kappa_h: float = 1.0,
) -> Dict:
    """SCRM-h DGP with independently varied s- and h-channel strength."""
    rng = np.random.default_rng(seed)
    specs = make_scrm_h_specs(m_design, n_design, state_design)
    params_full = [draw_item_beta_h_ar(spec, rng) for spec in specs]
    params = attenuate_scrm_h_channels(params_full, specs, kappa_s, kappa_h)
    gamma, theta = draw_person_traits(P, 0.0, rng)
    N = len(m_design)
    response_index = np.zeros((P, N), dtype=np.int64)
    for item, spec in enumerate(specs):
        probabilities = item_probs_scrm_h(spec, params[item], gamma, theta)
        for person in range(P):
            response_index[person, item] = int(rng.choice(spec.S, p=probabilities[person]))
    return {
        "P": P,
        "N": N,
        "m_design": list(m_design),
        "n_design": list(n_design),
        "state_design": list(state_design),
        "specs": specs,
        "params": params,
        "params_full": params_full,
        "gamma": gamma,
        "theta": theta,
        "rho": 0.0,
        "kappa_s": float(kappa_s),
        "kappa_h": float(kappa_h),
        "response_index": response_index,
        "seed": seed,
        "dgp": "SCRM-h_channels",
    }
