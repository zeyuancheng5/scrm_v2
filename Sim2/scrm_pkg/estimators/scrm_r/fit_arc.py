"""MML-EM fit for SCRM-rC (SCRM-r + κ A_s R_r γ θ)."""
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
from estimators.scrm_r.models_arc import make_scrm_rc_specs


def fit_scrm_rc(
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
    est_cov: bool = False,
    kappa_fixed: Optional[Sequence[Optional[float]]] = None,
) -> Dict[str, Any]:
    """Fit SCRM-rC.

    kappa_fixed: per-item pin; None → free κ, float → fix κ to that value.
    """
    del N
    accel = normalize_accel(accelerate)
    response_index = np.asarray(response_index, dtype=np.int64, order="C")
    specs = make_scrm_rc_specs(m_design, n_design, state_design, kappa_fixed=kappa_fixed)
    if params_init is not None:
        params = [np.asarray(p, dtype=np.float64).copy() for p in params_init]
        for sp, beta in zip(specs, params):
            if not sp.kappa_free:
                beta[sp.c_index] = float(sp.kappa_fixed)
    else:
        params = [
            sp.init_param(response_index[:, i], kickoff_point) for i, sp in enumerate(specs)
        ]

    cov0 = float(np.clip(cov_init, -0.99, 0.99))
    if coarse_to_fine:
        params, ll_c, _, _, tech_c = _em_loop_cached(
            specs, params, response_index, K_coarse,
            max_iter=max_iter_coarse, protect_iter=protect_coarse,
            tol_nll=tol_nll, tol_change=tol_change_coarse,
            mstep_maxiter=mstep_maxiter_coarse, verbose=verbose,
            accelerate=accel, accel_min_iter=accel_min_iter,
            cov=cov0, est_cov=False,
        )
        params, mml_LL, theta_s, theta_h, tech_f = _em_loop_cached(
            specs, params, response_index, K_fine,
            max_iter=max_iter_fine, protect_iter=protect_fine,
            tol_nll=tol_nll, tol_change=tol_change_fine,
            mstep_maxiter=mstep_maxiter_fine, verbose=verbose,
            accelerate=accel, accel_min_iter=accel_min_iter,
            cov=cov0, est_cov=est_cov,
        )
    else:
        ll_c = float("nan")
        tech_c = {"itertime": 0, "accel_count": 0, "stop_reason": "skipped", "converged": True}
        params, mml_LL, theta_s, theta_h, tech_f = _em_loop_cached(
            specs, params, response_index, K_fine,
            max_iter=max_iter_single, protect_iter=protect_fine,
            tol_nll=tol_nll, tol_change=tol_change_fine,
            mstep_maxiter=mstep_maxiter_fine, verbose=verbose,
            accelerate=accel, accel_min_iter=accel_min_iter,
            cov=cov0, est_cov=est_cov,
        )

    # enforce pins after EM
    for sp, beta in zip(specs, params):
        if not sp.kappa_free:
            beta[sp.c_index] = float(sp.kappa_fixed)

    cov_est = float(tech_f.get("cov", cov0))
    param_count = sum(sp.n_free() for sp in specs) + int(bool(est_cov))
    n_iter = int(tech_c.get("itertime", 0)) + int(tech_f["itertime"])
    n_kappa_free = sum(int(sp.kappa_free) for sp in specs)
    modelfit = {
        "LogLik": mml_LL,
        "-2LL": -2 * mml_LL,
        "AIC": -2 * mml_LL + 2 * param_count,
        "BIC": -2 * mml_LL + np.log(P) * param_count,
        "CAIC": -2 * mml_LL + param_count * (np.log(P) + 1),
        "param_count": param_count,
        "n_kappa_free": int(n_kappa_free),
        "converged": bool(tech_f["converged"]),
        "stop_reason": str(tech_f["stop_reason"]),
        "n_iter": n_iter,
        "last_nll_rate": float(tech_f["last_nll_rate"]),
        "last_param_change": float(tech_f["last_param_change"]),
    }
    return {
        "params": params,
        "specs": specs,
        "model": "SCRM-rC",
        "modelfit": modelfit,
        "cov_est": cov_est,
        "theta_s": theta_s,
        "theta_h": theta_h,
        "kappa_fixed": list(kappa_fixed) if kappa_fixed is not None else [None] * len(specs),
        "technical": {
            "param_mode": "AR_plus_kappa_A_R_g_t",
            "ll_coarse": ll_c,
            "accelerate": accel,
            "accel_count": int(tech_c.get("accel_count", 0)) + int(tech_f.get("accel_count", 0)),
            "stop_reason": modelfit["stop_reason"],
            "converged": modelfit["converged"],
            "coarse_to_fine": bool(coarse_to_fine),
            "est_cov": bool(est_cov),
            "cov_init": cov0,
            "cov_est": cov_est,
            "n_kappa_free": int(n_kappa_free),
        },
    }
