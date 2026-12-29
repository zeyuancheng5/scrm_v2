"""SCRM-r data-generating process (aligned with spec/研究规格.md)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from estimators.scrm_r.fisher import channel_AR, item_probs
from estimators.scrm_r.models import SCRM_rSpec, make_scrm_r_specs


def draw_person_traits(
    P: int,
    rho: float,
    rng: np.random.Generator,
    *,
    sigma_gamma: float = 1.0,
    sigma_theta: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """(γ, θ) ~ N(0, Σ) with Corr=ρ and given SDs."""
    sg, st = float(sigma_gamma), float(sigma_theta)
    cov = np.array(
        [[sg * sg, rho * sg * st], [rho * sg * st, st * st]], dtype=np.float64
    )
    z = rng.multivariate_normal([0.0, 0.0], cov, size=P)
    return z[:, 0], z[:, 1]


def draw_item_beta(
    spec: SCRM_rSpec,
    rng: np.random.Generator,
    *,
    a_lo: float = 0.5,
    a_hi: float = 1.5,
    b_scale_lo: float = 0.5,
    b_scale_hi: float = 1.5,
    rho_nonneg: bool = True,
) -> np.ndarray:
    """
    Structured random item parameters with SCRM-r identifying constraints:
      a0 = 0, ρ at r_min = 0, sum b = 0.
    Default (aligned with earlier recovery sims):
      a/ρ gaps ~ U(0.5,1.5); b = N(0,1)*U(0.5,1.5), centered.
    """
    beta = np.zeros(spec.n_params, dtype=np.float64)
    b = rng.normal(0.0, 1.0, size=spec.S)
    b = b - b.mean()
    scale = float(rng.uniform(b_scale_lo, b_scale_hi))
    beta[spec.b_slice] = b * scale

    a = np.zeros(spec.n, dtype=np.float64)
    if spec.n > 1:
        a[1:] = rng.uniform(a_lo, a_hi, size=spec.n - 1)
    beta[spec.a_slice] = a

    rho_g = np.zeros(spec.M_r, dtype=np.float64)
    if spec.M_r > 1:
        gaps = rng.uniform(a_lo, a_hi, size=spec.M_r - 1)
        if rho_nonneg:
            gaps = np.abs(gaps)
        rho_g[1:] = gaps
    beta[spec.rho_slice] = rho_g
    return beta


def simulate_scrm_r(
    P: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    rho: float,
    seed: int,
    *,
    sigma_gamma: float = 1.0,
    sigma_theta: float = 1.0,
    a_lo: float = 0.5,
    a_hi: float = 1.5,
    b_scale_lo: float = 0.5,
    b_scale_hi: float = 1.5,
    rho_nonneg: bool = True,
    # legacy alias
    strength: Optional[str] = None,
) -> Dict:
    """Draw persons, item params, and (s,h) response indices."""
    if strength is not None:
        lo_hi = {"weak": (0.05, 0.35), "normal": (0.5, 1.5), "strong": (0.8, 2.0)}.get(
            strength, (0.5, 1.5)
        )
        a_lo, a_hi = lo_hi

    rng = np.random.default_rng(seed)
    N = len(m_design)
    specs = make_scrm_r_specs(m_design, n_design, state_design)
    params = [
        draw_item_beta(
            sp,
            rng,
            a_lo=a_lo,
            a_hi=a_hi,
            b_scale_lo=b_scale_lo,
            b_scale_hi=b_scale_hi,
            rho_nonneg=rho_nonneg,
        )
        for sp in specs
    ]
    gamma, theta = draw_person_traits(
        P, rho, rng, sigma_gamma=sigma_gamma, sigma_theta=sigma_theta
    )

    response_index = np.zeros((P, N), dtype=np.int64)
    for i, sp in enumerate(specs):
        Pmat = item_probs(sp, params[i], gamma, theta)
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
        "sigma_gamma": float(sigma_gamma),
        "sigma_theta": float(sigma_theta),
        "response_index": response_index,
        "seed": seed,
        "dgp": "SCRM-r",
    }


def align_scrm_r_estimate(
    est_gamma: np.ndarray,
    est_theta: np.ndarray,
    true_gamma: np.ndarray,
    true_theta: np.ndarray,
    params: List[np.ndarray],
    specs: Sequence[SCRM_rSpec],
    *,
    flip_theta: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], bool, bool]:
    """
    Flip EAP (+ loadings) so corr with truth is positive.
    Under ρ≥0, set flip_theta=False (do not flip θ / ρ / R).
    """
    g = np.asarray(est_gamma, dtype=np.float64).copy()
    t = np.asarray(est_theta, dtype=np.float64).copy()
    flip_g = float(np.corrcoef(g, true_gamma)[0, 1]) < 0
    flip_t = bool(flip_theta) and float(np.corrcoef(t, true_theta)[0, 1]) < 0
    if flip_g:
        g = -g
    if flip_t:
        t = -t
    out_params = []
    for beta, sp in zip(params, specs):
        b = np.asarray(beta, dtype=np.float64).copy()
        if flip_g:
            b[sp.a_slice] *= -1.0
        if flip_t:
            b[sp.rho_slice] *= -1.0
        out_params.append(b)
    return g, t, out_params, flip_g, flip_t


def loading_metrics(
    true_params: Sequence[np.ndarray],
    est_params: Sequence[np.ndarray],
    specs: Sequence[SCRM_rSpec],
) -> Dict[str, float]:
    """Bias/RMSE/MAE/r for a, ρ, b, A, R after polarity aligned."""
    from sim.metrics import corr

    chunks = {k: [] for k in ("a", "rho", "b", "A", "R")}
    for tp, ep, sp in zip(true_params, est_params, specs):
        tp = np.asarray(tp)
        ep = np.asarray(ep)
        # free a gaps (exclude a0=0)
        if sp.n > 1:
            chunks["a"].append((tp[sp.a_slice][1:], ep[sp.a_slice][1:]))
        if sp.M_r > 1:
            chunks["rho"].append((tp[sp.rho_slice][1:], ep[sp.rho_slice][1:]))
        chunks["b"].append((tp[sp.b_slice], ep[sp.b_slice]))
        At, Rt = channel_AR(sp, tp)
        Ae, Re = channel_AR(sp, ep)
        chunks["A"].append((At, Ae))
        chunks["R"].append((Rt, Re))

    out: Dict[str, float] = {}
    for name, pairs in chunks.items():
        if not pairs:
            continue
        t = np.concatenate([p[0] for p in pairs])
        e = np.concatenate([p[1] for p in pairs])
        d = e - t
        out[f"{name}_bias"] = float(np.mean(d))
        out[f"{name}_rmse"] = float(np.sqrt(np.mean(d**2)))
        out[f"{name}_mae"] = float(np.mean(np.abs(d)))
        out[f"{name}_r"] = corr(t, e)
    return out
