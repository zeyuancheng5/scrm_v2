"""MML-EM fit with selected R increments allowed to be signed."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from estimators.scrm_r.fit import _em_loop_cached
from estimators.scrm_r.models_partial_relaxed import make_scrm_r_partial_relaxed_specs


def fit_scrm_r_partial_relaxed(
    P: int,
    N: int,
    m_design,
    n_design,
    state_design,
    response_index: np.ndarray,
    *,
    unrestricted_by_item: Sequence[Sequence[int]],
    params_init: Optional[Sequence[np.ndarray]] = None,
    cov_init: float = 0.0,
    est_cov: bool = True,
    K: int = 31,
    max_iter: int = 500,
    verbose: bool = False,
) -> dict[str, Any]:
    del N
    response_index = np.asarray(response_index, dtype=np.int64, order="C")
    specs = make_scrm_r_partial_relaxed_specs(
        m_design, n_design, state_design, unrestricted_by_item
    )
    params = (
        [spec.init_param(response_index[:, index]) for index, spec in enumerate(specs)]
        if params_init is None
        else [np.asarray(beta, dtype=np.float64).copy() for beta in params_init]
    )
    params, loglik, theta_s, theta_r, technical = _em_loop_cached(
        specs,
        params,
        response_index,
        K,
        max_iter=max_iter,
        protect_iter=3,
        tol_nll=1e-8,
        tol_change=1e-4,
        mstep_maxiter=40,
        verbose=verbose,
        accelerate="none",
        cov=float(cov_init),
        est_cov=bool(est_cov),
        stable_iter=1,
        require_both_criteria=False,
        stable_min_hits=1,
        parameter_change_only=True,
    )
    covariance = float(technical.get("cov", cov_init))
    param_count = sum(spec.n_free() for spec in specs) + int(bool(est_cov))
    modelfit = {
        "LogLik": float(loglik),
        "-2LL": float(-2.0 * loglik),
        "AIC": float(-2.0 * loglik + 2.0 * param_count),
        "BIC": float(-2.0 * loglik + np.log(P) * param_count),
        "CAIC": float(-2.0 * loglik + (np.log(P) + 1.0) * param_count),
        "param_count": int(param_count),
        "converged": bool(technical["converged"]),
        "stop_reason": str(technical["stop_reason"]),
        "n_iter": int(technical["itertime"]),
        "last_nll_rate": float(technical["last_nll_rate"]),
        "last_param_change": float(technical["last_param_change"]),
    }
    return {
        "params": params,
        "specs": specs,
        "model": "SCRM-r-partial-relaxed",
        "modelfit": modelfit,
        "cov_est": covariance,
        "theta_s": theta_s,
        "theta_h": theta_r,
        "technical": {
            **technical,
            "param_mode": "direct_AR_sumzero_selective_R",
            "unrestricted_by_item": [list(indices) for indices in unrestricted_by_item],
            "K_fine": int(K),
            "est_cov": bool(est_cov),
            "cov_init": float(cov_init),
            "cov_est": covariance,
        },
    }
