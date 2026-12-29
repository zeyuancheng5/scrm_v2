"""MML-EM fit for SCRM-hSh (within-s monotone L_{s,h})."""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

from estimators.ar_em_protocol import (
    ACCEL_MIN_ITER,
    ACCELERATE,
    K_FINE,
    KICKOFF_POINT,
    MAX_ITER_FINE,
    MSTEP_MAXITER_FINE,
    PROTECT_FINE,
    TOL_CHANGE,
    TOL_NLL,
    normalize_accel,
)
from estimators.scrm_h.em import fit_mml_em
from estimators.scrm_h.models_sh import make_l2sh_specs


def fit_scrm_h_sh(
    P: int,
    N: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence,
    response_index: np.ndarray,
    *,
    K: int = K_FINE,
    max_iter: int = MAX_ITER_FINE,
    protect_iter: int = PROTECT_FINE,
    tol_nll: float = TOL_NLL,
    tol_change: float = TOL_CHANGE,
    mstep_maxiter: int = MSTEP_MAXITER_FINE,
    accelerate: str = ACCELERATE,
    accel_min_iter: int = ACCEL_MIN_ITER,
    kickoff_point: float = KICKOFF_POINT,
    verbose: bool = False,
    params_init: Optional[Sequence[np.ndarray]] = None,
    cov_init: float = 0.0,
    est_cov: bool = False,
) -> Dict[str, Any]:
    """SCRM-hSh MML-EM (same protocol as ``fit_scrm_h``)."""
    del N
    accel = normalize_accel(accelerate)
    response_index = np.asarray(response_index, dtype=np.int64, order="C")
    specs = make_l2sh_specs(m_design, n_design, state_design)
    if params_init is None:
        params_init = [
            sp.init_param(response_index[:, i], kickoff_point)
            for i, sp in enumerate(specs)
        ]
    out = fit_mml_em(
        P,
        len(m_design),
        m_design,
        n_design,
        state_design,
        response_index,
        model="SCRM-hSh",
        specs=specs,
        params_init=params_init,
        K=K,
        est_cov=bool(est_cov),
        cov_init=float(cov_init),
        max_iter=max_iter,
        protect_iter=protect_iter,
        tol_nll=tol_nll,
        tol_change=tol_change,
        mstep_maxiter=mstep_maxiter,
        verbose=verbose,
        accelerate=accel,
        accel_min_iter=accel_min_iter,
    )
    mf = dict(out["modelfit"])
    tech_src = out.get("technical", {})
    out["model"] = "SCRM-hSh"
    out["specs"] = specs
    out["modelfit"] = mf
    out["technical"] = {
        "param_mode": "within_s_L_C_eps",
        "coarse_to_fine": False,
        "accelerate": accel,
        "accel_count": int(mf.get("accel_count", tech_src.get("accel_count", 0))),
        "stop_reason": str(mf.get("stop_reason", "")),
        "converged": bool(mf.get("converged", False)),
        "K": int(K),
    }
    return out
