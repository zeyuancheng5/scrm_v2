"""MML-EM fit for constrained 1D-NRM (2D-NRM with a2 == 0) on the common GH grid."""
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
from estimators.scrm_r.models_nrm1d import make_nrm1d_ingrid_specs


def fit_nrm1d_ingrid(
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
    max_iter_fine: int = MAX_ITER_SINGLE,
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
    stable_iter: int = 1,
    require_both_criteria: bool = False,
    stable_min_hits: int = 1,
    parameter_change_only: bool = True,
) -> Dict[str, Any]:
    """Fit constrained 1D-NRM via 1D Gauss-Hermite MML-EM (mathematically identical to 2D GH with a2=0)."""
    del N
    accel = normalize_accel(accelerate)
    response_index = np.asarray(response_index, dtype=np.int64, order="C")
    specs = make_nrm1d_ingrid_specs(m_design, n_design, state_design)

    if params_init is not None:
        params = [np.asarray(p, dtype=np.float64).copy() for p in params_init]
    else:
        params = [sp.init_param(response_index[:, i], kickoff_point) for i, sp in enumerate(specs)]

    if coarse_to_fine:
        params, _, _, _, tech_c = _em_loop_cached(
            specs, params, response_index, int(K_coarse),
            max_iter=max_iter_coarse, protect_iter=protect_coarse,
            tol_nll=tol_nll, tol_change=tol_change_coarse,
            mstep_maxiter=mstep_maxiter_coarse, verbose=verbose,
            accelerate=accel, accel_min_iter=accel_min_iter,
            cov=0.0, est_cov=False,
            stable_iter=stable_iter,
            require_both_criteria=require_both_criteria,
            stable_min_hits=stable_min_hits,
            parameter_change_only=parameter_change_only,
            one_dim=True,
        )
        params, mml_LL, theta_s, theta_h, tech_f = _em_loop_cached(
            specs, params, response_index, int(K_fine),
            max_iter=max_iter_fine, protect_iter=protect_fine,
            tol_nll=tol_nll, tol_change=tol_change_fine,
            mstep_maxiter=mstep_maxiter_fine, verbose=verbose,
            accelerate=accel, accel_min_iter=accel_min_iter,
            cov=0.0, est_cov=False,
            stable_iter=stable_iter,
            require_both_criteria=require_both_criteria,
            stable_min_hits=stable_min_hits,
            parameter_change_only=parameter_change_only,
            one_dim=True,
        )
    else:
        tech_c = {"itertime": 0, "accel_count": 0, "stop_reason": "skipped", "converged": True}
        params, mml_LL, theta_s, theta_h, tech_f = _em_loop_cached(
            specs, params, response_index, int(K_fine),
            max_iter=max_iter_fine, protect_iter=protect_fine,
            tol_nll=tol_nll, tol_change=tol_change_fine,
            mstep_maxiter=mstep_maxiter_fine, verbose=verbose,
            accelerate=accel, accel_min_iter=accel_min_iter,
            cov=0.0, est_cov=False,
            stable_iter=stable_iter,
            require_both_criteria=require_both_criteria,
            stable_min_hits=stable_min_hits,
            parameter_change_only=parameter_change_only,
            one_dim=True,
        )

    param_count = int(sum(sp.n_free() for sp in specs))
    neg2ll = float(-2.0 * mml_LL)
    modelfit = {
        "LogLik": float(mml_LL),
        "-2LL": neg2ll,
        "AIC": neg2ll + 2.0 * param_count,
        "BIC": neg2ll + param_count * float(np.log(P)),
        "CAIC": neg2ll + param_count * (float(np.log(P)) + 1.0),
        "param_count": param_count,
        "converged": bool(tech_f["converged"]),
        "stop_reason": str(tech_f["stop_reason"]),
        "n_iter": int(tech_c.get("itertime", 0)) + int(tech_f["itertime"]),
        "last_param_change": float(tech_f["last_param_change"]),
    }
    return {
        "params": params,
        "specs": specs,
        "model": "1D-NRM",
        "modelfit": modelfit,
        "cov_est": 0.0,
        "theta_s": theta_s,
        "theta_h": theta_h,
        "technical": {
            "quadrature": f"1D {K_coarse} -> {K_fine}" if coarse_to_fine else f"1D {K_fine}",
            "K_coarse": int(K_coarse),
            "K_fine": int(K_fine),
            "coarse_to_fine": bool(coarse_to_fine),
            "est_cov": False,
            "cov": 0.0,
            "itertime_coarse": int(tech_c.get("itertime", 0)),
            "itertime_fine": int(tech_f["itertime"]),
            "stop_reason": modelfit["stop_reason"],
            "converged": modelfit["converged"],
            "tol_change": float(tol_change_fine),
            "mstep_maxiter": int(mstep_maxiter_fine),
            "accelerate": accel,
            "parameter_change_only": bool(parameter_change_only),
        },
    }
