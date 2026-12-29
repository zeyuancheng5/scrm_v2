"""MML-EM fit for SCRM-Linear (coarse-to-fine matching SCRM protocol)."""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

from estimators.ar_em_protocol import (
    ACCEL_MIN_ITER,
    ACCELERATE,
    K_COARSE,
    K_FINE,
    KICKOFF_POINT,
    MAX_ITER_COARSE,
    MAX_ITER_FINE,
    MAX_ITER_SINGLE,
    MSTEP_MAXITER_COARSE,
    MSTEP_MAXITER_FINE,
    PROTECT_COARSE,
    PROTECT_FINE,
    TOL_CHANGE,
    TOL_NLL,
    normalize_accel,
)
from estimators.scrm_r.fit import _em_loop_cached
from estimators.scrm_r.models_linear import make_scrm_linear_specs


def fit_scrm_linear(
    P: int,
    N: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence,
    response_index: np.ndarray,
    *,
    K_coarse: int = K_COARSE,
    K_fine: int = K_FINE,
    coarse_to_fine: bool = True,
    kickoff_point: float = KICKOFF_POINT,
    max_iter_coarse: int = MAX_ITER_COARSE,
    max_iter_fine: int = MAX_ITER_FINE,
    max_iter_single: int = MAX_ITER_SINGLE,
    protect_coarse: int = PROTECT_COARSE,
    protect_fine: int = PROTECT_FINE,
    tol_nll: float = TOL_NLL,
    tol_change_coarse: float = TOL_CHANGE,
    tol_change_fine: float = TOL_CHANGE,
    mstep_maxiter_coarse: int = MSTEP_MAXITER_COARSE,
    mstep_maxiter_fine: int = MSTEP_MAXITER_FINE,
    accelerate: str = ACCELERATE,
    accel_min_iter: int = ACCEL_MIN_ITER,
    verbose: bool = False,
    params_init: Optional[Sequence[np.ndarray]] = None,
    cov_init: float = 0.0,
    est_cov: bool = True,
    stable_iter: int = 1,
    require_both_criteria: bool = False,
    stable_min_hits: int = 1,
    parameter_change_only: bool = True,
) -> Dict[str, Any]:
    """Fit SCRM-Linear via MML-EM (coarse K=11 -> fine K=31 by default)."""
    del N
    response_index = np.asarray(response_index, dtype=np.int64, order="C")
    specs = make_scrm_linear_specs(m_design, n_design, state_design)
    accel = normalize_accel(accelerate)
    if params_init is not None:
        params = [np.asarray(p, dtype=np.float64).copy() for p in params_init]
    else:
        params = [sp.init_param(response_index[:, i], kickoff_point) for i, sp in enumerate(specs)]

    cov0 = float(np.clip(cov_init, -0.99, 0.99))
    if coarse_to_fine:
        params, _, _, _, tech_c = _em_loop_cached(
            specs, params, response_index, int(K_coarse),
            max_iter=int(max_iter_coarse), protect_iter=int(protect_coarse),
            tol_nll=tol_nll, tol_change=tol_change_coarse,
            mstep_maxiter=mstep_maxiter_coarse, verbose=verbose,
            accelerate=accel, accel_min_iter=accel_min_iter,
            cov=cov0, est_cov=est_cov,
            stable_iter=stable_iter,
            require_both_criteria=require_both_criteria,
            stable_min_hits=stable_min_hits,
            parameter_change_only=parameter_change_only,
        )
        cov_c = float(tech_c.get("cov", tech_c.get("cov_final", cov0)))
        params, mml_LL, theta_s, theta_h, tech = _em_loop_cached(
            specs, params, response_index, int(K_fine),
            max_iter=int(max_iter_fine), protect_iter=int(protect_fine),
            tol_nll=tol_nll, tol_change=tol_change_fine,
            mstep_maxiter=mstep_maxiter_fine, verbose=verbose,
            accelerate=accel, accel_min_iter=accel_min_iter,
            cov=cov_c, est_cov=est_cov,
            stable_iter=stable_iter,
            require_both_criteria=require_both_criteria,
            stable_min_hits=stable_min_hits,
            parameter_change_only=parameter_change_only,
        )
        tech["itertime_coarse"] = tech_c["itertime"]
        tech["itertime_fine"] = tech["itertime"]
        tech["itertime"] = int(tech_c["itertime"]) + int(tech["itertime"])
    else:
        params, mml_LL, theta_s, theta_h, tech = _em_loop_cached(
            specs, params, response_index, int(K_fine),
            max_iter=int(max_iter_single), protect_iter=int(protect_fine),
            tol_nll=tol_nll, tol_change=tol_change_fine,
            mstep_maxiter=mstep_maxiter_fine, verbose=verbose,
            accelerate=accel, accel_min_iter=accel_min_iter,
            cov=cov0, est_cov=est_cov,
            stable_iter=stable_iter,
            require_both_criteria=require_both_criteria,
            stable_min_hits=stable_min_hits,
            parameter_change_only=parameter_change_only,
        )

    cov_est = float(tech.get("cov", tech.get("cov_final", tech.get("cov_list", [cov0])[-1] if tech.get("cov_list") else cov0)))
    param_count = int(sum(sp.n_free() for sp in specs) + (1 if est_cov else 0))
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
        "n_iter": int(tech["itertime"]),
    }
    return {
        "params": params,
        "specs": specs,
        "model": "SCRM-Linear",
        "modelfit": modelfit,
        "cov_est": cov_est,
        "theta_s": theta_s,
        "theta_h": theta_h,
        "technical": tech,
    }
