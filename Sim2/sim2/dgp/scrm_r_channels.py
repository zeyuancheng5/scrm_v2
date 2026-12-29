"""Sim2 data-generating process — ported verbatim from the S5 / ChannelPlus study.

Source of truth (read-only reference, not imported at run time):

  results/package/fitting_package/sim/dgp/dgp_scrm_r_ar.py   -> item parameter draws
  results/package/fitting_package/sim/dgp/dgp_scrm_r.py      -> person trait draws
  results/package/fitting_package/sim/dgp/channel_attenuation.py -> kappa scaling

Two deliberate differences from that source, and nothing else:

1. **kappa is no longer clipped into [0, 1].**  The old
   ``attenuate_channels`` did ``np.clip(kappa_s, 0.0, 1.0)``, so every
   extrapolation cell (kappa = 3) was silently generated as kappa = 1 and would
   have duplicated the (1, 1) cell.  Here kappa is clipped into
   ``[0, KAPPA_MAX]`` instead, so kappa < 1 attenuates and kappa > 1 amplifies.
2. **Everything is local**: the module imports the vendored estimators only, so
   the package runs on a bare server with numpy/scipy.

The item-parameter and person-trait draws are untouched, so with kappa = 1 the
generated data is the same design as before (increments i.i.d. ``U(0.3, 1.5)``,
``b ~ N(0,1) * U(0.5,1.5)`` centered, rho = 0).
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

import config_sim2 as C

from estimators.scrm_r.fisher import item_probs
from estimators.scrm_r.models_ar import make_scrm_r_specs
from estimators.scrm_r.reparam_ar import sample_monotone_sumzero


# --------------------------------------------------------------------------- design
def feasible_states(m: int, n: int) -> List[Tuple[int, int]]:
    """All (s, h) answer states available when an item has ``n`` options, ``m`` correct.

    ``s`` = number of options chosen, ``h`` = number of correct options chosen,
    constrained by the key length: ``s - (n - m) <= h <= min(m, s)``.
    """
    out: List[Tuple[int, int]] = []
    for s in range(1, int(n) + 1):
        h_min = max(0, s - (int(n) - int(m)))
        h_max = min(int(m), s)
        for h in range(h_min, h_max + 1):
            out.append((s, h))
    return out


def homogeneous_design(
    n_items: int,
    m: int,
    n: int,
) -> Tuple[List[int], List[int], List[List[Tuple[int, int]]]]:
    """m/n/state designs for ``n_items`` identical items (same call as the old study)."""
    states = feasible_states(m, n)
    return (
        [int(m)] * int(n_items),
        [int(n)] * int(n_items),
        [list(states) for _ in range(int(n_items))],
    )


# --------------------------------------------------------------------------- draws
def draw_person_traits(
    P: int,
    rho: float,
    rng: np.random.Generator,
    *,
    sigma_gamma: float = 1.0,
    sigma_theta: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """(gamma, theta) ~ N(0, Sigma) with correlation ``rho`` and unit variances."""
    sg, st = float(sigma_gamma), float(sigma_theta)
    cov = np.array([[sg * sg, rho * sg * st], [rho * sg * st, st * st]], dtype=np.float64)
    z = rng.multivariate_normal([0.0, 0.0], cov, size=int(P))
    return z[:, 0], z[:, 1]


def draw_item_beta_ar(
    spec,
    rng: np.random.Generator,
    *,
    delta_lo: float = C.DGP_DELTA_LO,
    delta_hi: float = C.DGP_DELTA_HI,
    b_scale_lo: float = C.DGP_B_SCALE_LO,
    b_scale_hi: float = C.DGP_B_SCALE_HI,
) -> np.ndarray:
    """Random SCRM-r item parameters.

    ``b``: ``N(0,1)`` scaled by ``U(0.5, 1.5)`` and centered (sum-zero).
    ``A_s`` / ``R_r``: nonnegative increments i.i.d. ``U(delta_lo, delta_hi)``,
    embedded into monotone sum-zero level vectors.
    """
    beta = np.zeros(spec.n_params, dtype=np.float64)
    b = rng.normal(0.0, 1.0, size=spec.S)
    b = b - b.mean()
    beta[spec.b_slice] = b * float(rng.uniform(b_scale_lo, b_scale_hi))
    if spec.n_a >= 2:
        beta[spec.A_slice] = sample_monotone_sumzero(rng, spec.n_a, delta_lo, delta_hi)
    if spec.n_r >= 2:
        beta[spec.R_slice] = sample_monotone_sumzero(rng, spec.n_r, delta_lo, delta_hi)
    return beta


# --------------------------------------------------------------------------- kappa
def attenuate_channels(
    params: Sequence[np.ndarray],
    specs: Sequence,
    kappa_s: float = 1.0,
    kappa_r: float = 1.0,
    *,
    kappa_max: float = C.KAPPA_MAX,
) -> List[np.ndarray]:
    """Scale the ``A_s`` channel by ``kappa_s`` and the ``R_r`` channel by ``kappa_r``.

    Same arithmetic as the earlier study, except the ceiling is ``kappa_max``
    instead of 1.0.  ``kappa = 1`` leaves the drawn parameters untouched,
    ``kappa < 1`` shrinks a channel toward zero, ``kappa > 1`` amplifies it.
    """
    ks = float(np.clip(kappa_s, 0.0, float(kappa_max)))
    kr = float(np.clip(kappa_r, 0.0, float(kappa_max)))
    out: List[np.ndarray] = []
    for beta, sp in zip(params, specs):
        b = np.asarray(beta, dtype=np.float64).copy()
        if hasattr(sp, "A_slice"):
            b[sp.A_slice] *= ks
        if hasattr(sp, "R_slice"):
            b[sp.R_slice] *= kr
        out.append(b)
    return out


# --------------------------------------------------------------------------- generate
def simulate_scrm_r_channels(
    P: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    seed: int,
    *,
    kappa_s: float = 1.0,
    kappa_r: float = 1.0,
    rho: float = C.DGP_RHO_TRUE,
    kappa_max: float = C.KAPPA_MAX,
) -> Dict:
    """Draw one replication: item parameters, person traits, and response indices."""
    rng = np.random.default_rng(int(seed))
    specs = make_scrm_r_specs(m_design, n_design, state_design)
    params_full = [draw_item_beta_ar(sp, rng) for sp in specs]
    params = attenuate_channels(params_full, specs, kappa_s, kappa_r, kappa_max=kappa_max)
    gamma, theta = draw_person_traits(int(P), float(rho), rng)

    N = len(m_design)
    response_index = np.zeros((int(P), N), dtype=np.int64)
    for i, sp in enumerate(specs):
        pmat = item_probs(sp, params[i], gamma, theta)
        # cumulative-sampling is what the earlier study used; looping per person
        # keeps the random stream identical to it.
        for j in range(int(P)):
            response_index[j, i] = int(rng.choice(sp.S, p=pmat[j]))

    return {
        "P": int(P),
        "N": int(N),
        "m_design": list(m_design),
        "n_design": list(n_design),
        "state_design": list(state_design),
        "specs": specs,
        "params": params,
        "params_full": params_full,
        "gamma": gamma,
        "theta": theta,
        "rho": float(rho),
        "kappa_s": float(kappa_s),
        "kappa_r": float(kappa_r),
        "response_index": response_index,
        "seed": int(seed),
        "dgp": "SCRM-r_channels",
    }
