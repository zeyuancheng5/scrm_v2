"""S3+ DGP: emp-calibrated templates with s/r channel attenuation."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from estimators.scrm_r.fisher import item_probs
from sim.dgp.dgp_scrm_r import draw_person_traits
from sim.dgp.dgp_scrm_h import item_probs_scrm_h
from sim.dgp.channel_attenuation import attenuate_channels


def simulate_s3plus(
    P: int,
    specs,
    params: List[np.ndarray],
    state_design: Sequence,
    m_design: Sequence[int],
    n_design: Sequence[int],
    seed: int,
    *,
    kappa_s: float = 1.0,
    kappa_r: float = 1.0,
    truth_model: str = "SCRM-r",
    scrm_h_specs=None,
    scrm_h_params: List[np.ndarray] | None = None,
) -> Dict:
    """
    Emp-calibrated simulation with controlled s- and r-channel strength.

    κ_s scales A_s (γ via s); κ_r scales R_r (θ via r). Person layer ρ ≡ 0.
    """
    rng = np.random.default_rng(seed)
    gamma, theta = draw_person_traits(P, 0.0, rng)
    N = len(specs)
    ri = np.zeros((P, N), dtype=np.int64)

    if truth_model == "SCRM-h":
        if scrm_h_specs is None or scrm_h_params is None:
            raise ValueError("SCRM-h truth requires scrm_h_specs and scrm_h_params")
        use_specs, use_params = scrm_h_specs, scrm_h_params
        prob_fn = item_probs_scrm_h
        dgp_tag = "SCRM-h_empcal"
    else:
        use_specs, use_params = specs, attenuate_channels(params, specs, kappa_s, kappa_r)
        prob_fn = item_probs
        dgp_tag = "SCRM-r_empcal"

    for i, sp in enumerate(use_specs):
        pmat = prob_fn(sp, use_params[i], gamma, theta)
        for j in range(P):
            ri[j, i] = int(rng.choice(sp.S, p=pmat[j]))

    return {
        "response_index": ri,
        "gamma": gamma,
        "theta": theta,
        "specs": use_specs,
        "params": use_params,
        "m_design": list(m_design),
        "n_design": list(n_design),
        "state_design": list(state_design),
        "P": P,
        "N": N,
        "dgp": dgp_tag,
        "seed": seed,
        "kappa_s": float(kappa_s),
        "kappa_r": float(kappa_r),
        "truth_model": truth_model,
    }
