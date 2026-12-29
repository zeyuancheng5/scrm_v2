"""DGP for SCRM-h (true model = direct monotone sum-zero A/C)."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from estimators.scrm_h.models_ar import SCRM_hSpec, make_scrm_h_specs
from estimators.scrm_r.reparam_ar import sample_monotone_sumzero
from sim.dgp.dgp_scrm_r import draw_person_traits


def _softmax_rows(eta: np.ndarray) -> np.ndarray:
    eta = np.clip(eta, -75.0, 75.0)
    eta = eta - eta.max(axis=1, keepdims=True)
    e = np.exp(eta)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-300)


def item_probs_scrm_h(
    spec: SCRM_hSpec,
    beta: np.ndarray,
    gamma: np.ndarray,
    theta: np.ndarray,
) -> np.ndarray:
    beta = np.asarray(beta, dtype=np.float64)
    A = beta[spec.A_slice][spec.s_vals - 1]
    C = beta[spec.C_slice][spec.h_vals]
    b = beta[spec.b_slice]
    eta = b[None, :] + np.asarray(gamma)[:, None] * A[None, :] + np.asarray(theta)[:, None] * C[None, :]
    return _softmax_rows(eta)


def draw_item_beta_ar(
    spec: SCRM_hSpec,
    rng: np.random.Generator,
    *,
    delta_lo: float = 0.3,
    delta_hi: float = 1.5,
    b_scale_lo: float = 0.5,
    b_scale_hi: float = 1.5,
) -> np.ndarray:
    beta = np.zeros(spec.n_params, dtype=np.float64)
    b = rng.normal(0.0, 1.0, size=spec.S)
    b = b - b.mean()
    beta[spec.b_slice] = b * float(rng.uniform(b_scale_lo, b_scale_hi))
    if spec.n_a >= 2:
        beta[spec.A_slice] = sample_monotone_sumzero(rng, spec.n_a, delta_lo, delta_hi)
    if spec.n_c >= 2:
        beta[spec.C_slice] = sample_monotone_sumzero(rng, spec.n_c, delta_lo, delta_hi)
    return beta


def simulate_scrm_h(
    P: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    rho: float,
    seed: int,
) -> Dict:
    rng = np.random.default_rng(seed)
    specs = make_scrm_h_specs(m_design, n_design, state_design)
    params = [draw_item_beta_ar(sp, rng) for sp in specs]
    gamma, theta = draw_person_traits(P, rho, rng)
    N = len(m_design)
    response_index = np.zeros((P, N), dtype=np.int64)
    for i, sp in enumerate(specs):
        Pmat = item_probs_scrm_h(sp, params[i], gamma, theta)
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
        "dgp": "SCRM-h",
    }


def align_scrm_h_estimate(
    est_gamma: np.ndarray,
    est_theta: np.ndarray,
    true_gamma: np.ndarray,
    true_theta: np.ndarray,
    params: List[np.ndarray],
    specs: Sequence[SCRM_hSpec],
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], bool, bool]:
    g = np.asarray(est_gamma, dtype=np.float64).copy()
    t = np.asarray(est_theta, dtype=np.float64).copy()
    flip_g = float(np.corrcoef(g, true_gamma)[0, 1]) < 0
    flip_t = float(np.corrcoef(t, true_theta)[0, 1]) < 0
    if flip_g:
        g = -g
    if flip_t:
        t = -t
    out_params = []
    for beta, sp in zip(params, specs):
        b = np.asarray(beta, dtype=np.float64).copy()
        if flip_g:
            b[sp.A_slice] *= -1.0
        if flip_t:
            b[sp.C_slice] *= -1.0
        out_params.append(b)
    return g, t, out_params, flip_g, flip_t


def loading_metrics_ar(
    true_params: Sequence[np.ndarray],
    est_params: Sequence[np.ndarray],
    specs: Sequence[SCRM_hSpec],
) -> Dict[str, float]:
    from sim.common.item_param_recovery import loading_metrics_scrm_h_ar

    return loading_metrics_scrm_h_ar(true_params, est_params, specs)
