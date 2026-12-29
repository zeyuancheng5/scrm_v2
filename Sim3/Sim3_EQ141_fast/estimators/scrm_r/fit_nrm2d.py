"""MML-EM fit for Unrestricted 2D-NRM."""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

from estimators.ar_em_protocol import (
    ACCEL_MIN_ITER,
    ACCELERATE,
    KICKOFF_POINT,
    MAX_ITER_SINGLE,
    MSTEP_MAXITER_FINE,
    PROTECT_FINE,
    TOL_CHANGE,
    TOL_NLL,
    normalize_accel,
)
from estimators.scrm_r.fit import _em_loop_cached
from estimators.scrm_r.models_nrm2d import make_nrm2d_unrestricted_specs


def fit_nrm2d_unrestricted(
    P: int,
    N: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence,
    response_index: np.ndarray,
    *,
    K_fine: int = 15,
    kickoff_point: float = KICKOFF_POINT,
    max_iter_single: int = MAX_ITER_SINGLE,
    protect_fine: int = PROTECT_FINE,
    tol_nll: float = TOL_NLL,
    tol_change_fine: float = TOL_CHANGE,
    mstep_maxiter_fine: int = MSTEP_MAXITER_FINE,
    accelerate: str = ACCELERATE,
    accel_min_iter: int = ACCEL_MIN_ITER,
    verbose: bool = False,
    params_init: Optional[Sequence[np.ndarray]] = None,
    stable_iter: int = 1,
    require_both_criteria: bool = False,
    stable_min_hits: int = 1,
    parameter_change_only: bool = True,
) -> Dict[str, Any]:
    """Fit Unrestricted 2D-NRM (orthogonal N(0, I_2)) via MML-EM."""
    del N
    response_index = np.asarray(response_index, dtype=np.int64, order="C")
    specs = make_nrm2d_unrestricted_specs(m_design, n_design, state_design)
    accel = normalize_accel(accelerate)
    if params_init is not None:
        params = [np.asarray(p, dtype=np.float64).copy() for p in params_init]
    else:
        params = [sp.init_param(response_index[:, i], kickoff_point) for i, sp in enumerate(specs)]

    params, mml_LL, theta_s, theta_h, tech = _em_loop_cached(
        specs,
        params,
        response_index,
        int(K_fine),
        max_iter=int(max_iter_single),
        protect_iter=int(protect_fine),
        tol_nll=tol_nll,
        tol_change=tol_change_fine,
        mstep_maxiter=mstep_maxiter_fine,
        verbose=verbose,
        accelerate=accel,
        accel_min_iter=accel_min_iter,
        cov=0.0,
        est_cov=False,
        stable_iter=stable_iter,
        require_both_criteria=require_both_criteria,
        stable_min_hits=stable_min_hits,
        parameter_change_only=parameter_change_only,
    )
    param_count = int(sum(sp.n_free() for sp in specs))
    neg2ll = float(-2.0 * mml_LL)
    aic = neg2ll + 2.0 * param_count
    bic = neg2ll + param_count * float(np.log(P))
    caic = neg2ll + param_count * (float(np.log(P)) + 1.0)
    modelfit = {
        "LogLik": float(mml_LL),
        "-2LL": neg2ll,
        "AIC": aic,
        "BIC": bic,
        "CAIC": caic,
        "param_count": param_count,
        "converged": bool(tech["converged"]),
        "stop_reason": str(tech["stop_reason"]),
    }
    return {
        "params": params,
        "specs": specs,
        "model": "2D-NRM (unrestricted)",
        "modelfit": modelfit,
        "cov_est": 0.0,
        "theta_s": theta_s,
        "theta_h": theta_h,
        "technical": tech,
    }
