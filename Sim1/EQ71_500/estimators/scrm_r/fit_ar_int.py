"""MML-EM fit for SCRM-r-Int (W·A·R·γθ interaction)."""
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
from estimators.scrm_r.models_ar_int import init_int_from_scrm_r, make_scrm_r_int_specs


def fit_scrm_r_ar_int(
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
    ar_init: Optional[Dict[str, Any]] = None,
    cov_init: float = 0.0,
    est_cov: bool = False,
    stable_iter: int = 1,
    require_both_criteria: bool = False,
    stable_min_hits: int = 1,
    parameter_change_only: bool = True,
) -> Dict[str, Any]:
    """
    SCRM-r-Int MML-EM.

    ``ar_init``: optional ``{params, specs}`` from fitted SCRM-r (W starts at 0).
    """
    del N
    accel = normalize_accel(accelerate)
    response_index = np.asarray(response_index, dtype=np.int64, order="C")
    specs = make_scrm_r_int_specs(m_design, n_design, state_design)
    if params_init is not None:
        params = [np.asarray(p, dtype=np.float64).copy() for p in params_init]
    elif ar_init is not None:
        ar_params = ar_init["params"]
        ar_specs = ar_init["specs"]
        params = [
            init_int_from_scrm_r(sp, ar_sp, ar_p)
            for sp, ar_sp, ar_p in zip(specs, ar_specs, ar_params)
        ]
    else:
        params = [
            sp.init_param(response_index[:, i], kickoff_point) for i, sp in enumerate(specs)
        ]

    cov0 = float(np.clip(cov_init, -0.99, 0.99))
    if coarse_to_fine:
        params, ll_c, _, _, tech_c = _em_loop_cached(
            specs,
            params,
            response_index,
            K_coarse,
            max_iter=max_iter_coarse,
            protect_iter=protect_coarse,
            tol_nll=tol_nll,
            tol_change=tol_change_coarse,
            mstep_maxiter=mstep_maxiter_coarse,
            verbose=verbose,
            accelerate=accel,
            accel_min_iter=accel_min_iter,
            cov=cov0,
            est_cov=est_cov,
            stable_iter=stable_iter,
            require_both_criteria=require_both_criteria,
            stable_min_hits=stable_min_hits,
            parameter_change_only=parameter_change_only,
        )
        cov_fine_init = float(tech_c.get("cov", cov0)) if est_cov else cov0
        params, mml_LL, theta_s, theta_h, tech_f = _em_loop_cached(
            specs,
            params,
            response_index,
            K_fine,
            max_iter=max_iter_fine,
            protect_iter=protect_fine,
            tol_nll=tol_nll,
            tol_change=tol_change_fine,
            mstep_maxiter=mstep_maxiter_fine,
            verbose=verbose,
            accelerate=accel,
            accel_min_iter=accel_min_iter,
            cov=cov_fine_init,
            est_cov=est_cov,
            stable_iter=stable_iter,
            require_both_criteria=require_both_criteria,
            stable_min_hits=stable_min_hits,
            parameter_change_only=parameter_change_only,
        )
    else:
        ll_c = float("nan")
        tech_c = {"itertime": 0, "accel_count": 0, "stop_reason": "skipped", "converged": True}
        params, mml_LL, theta_s, theta_h, tech_f = _em_loop_cached(
            specs,
            params,
            response_index,
            K_fine,
            max_iter=max_iter_single,
            protect_iter=protect_fine,
            tol_nll=tol_nll,
            tol_change=tol_change_fine,
            mstep_maxiter=mstep_maxiter_fine,
            verbose=verbose,
            accelerate=accel,
            accel_min_iter=accel_min_iter,
            cov=cov0,
            est_cov=est_cov,
            stable_iter=stable_iter,
            require_both_criteria=require_both_criteria,
            stable_min_hits=stable_min_hits,
            parameter_change_only=parameter_change_only,
        )

    cov_est = float(tech_f.get("cov", cov0))
    stop_reason = str(tech_f["stop_reason"])
    converged = bool(tech_f["converged"])
    nested_fallback = False
    # Nested safeguard: at W=0 the model equals SCRM_r; never report a worse LL
    # than the warm start (nonlinear EM can wander downhill from W=0).
    if ar_init is not None:
        from estimators.scrm_r.quadrature import ghnodes_2d
        from estimators.scrm_r.fit import e_step_cached, _build_cached_bundles

        warm_params = [
            init_int_from_scrm_r(sp, ar_sp, ar_p)
            for sp, ar_sp, ar_p in zip(specs, ar_init["specs"], ar_init["params"])
        ]
        (th0, th1), weight = ghnodes_2d(cov=cov_est, K=int(K_fine))
        bundles = _build_cached_bundles(specs, th0, th1)
        _, warm_ll = e_step_cached(specs, warm_params, response_index, bundles, weight, th0=th0, th1=th1)
        if mml_LL < warm_ll - 1e-6:
            params = warm_params
            mml_LL = float(warm_ll)
            # EAP at W=0 warm
            w, _ = e_step_cached(specs, params, response_index, bundles, weight, th0=th0, th1=th1)
            theta_s = (th0[:, None] * w).sum(axis=0)
            theta_h = (th1[:, None] * w).sum(axis=0)
            nested_fallback = True
            stop_reason = "fallback_W0_nested"
            converged = False

    if nested_fallback:
        # Effective model is W≡0 (= SCRM_r); do not charge free W parameters.
        param_count = sum(sp.n_free() - 1 for sp in specs) + int(bool(est_cov))
    else:
        param_count = sum(sp.n_free() for sp in specs) + int(bool(est_cov))
    n_iter = int(tech_c.get("itertime", 0)) + int(tech_f["itertime"])
    Ws = [float(p[sp.W_slice.start]) for sp, p in zip(specs, params)]
    modelfit = {
        "LogLik": mml_LL,
        "-2LL": -2 * mml_LL,
        "AIC": -2 * mml_LL + 2 * param_count,
        "BIC": -2 * mml_LL + np.log(P) * param_count,
        "CAIC": -2 * mml_LL + param_count * (np.log(P) + 1),
        "param_count": param_count,
        "converged": bool(converged),
        "fit_valid": bool(converged and not nested_fallback),
        "stop_reason": stop_reason,
        "n_iter": n_iter,
        "last_nll_rate": float(tech_f["last_nll_rate"]),
        "last_param_change": float(tech_f["last_param_change"]),
    }
    return {
        "params": params,
        "specs": specs,
        "model": "SCRM-r_Int",
        "modelfit": modelfit,
        "cov_est": cov_est,
        "theta_s": theta_s,
        "theta_h": theta_h,
        "W_by_item": np.asarray(Ws, dtype=np.float64),
        "technical": {
            "param_mode": "direct_AR_sumzero_plus_W_AR_gt",
            "ll_coarse": ll_c,
            "accelerate": accel,
            "accel_count": int(tech_c.get("accel_count", 0)) + int(tech_f.get("accel_count", 0)),
            "stop_reason": modelfit["stop_reason"],
            "converged": modelfit["converged"],
            "coarse_to_fine": bool(coarse_to_fine),
            "est_cov": bool(est_cov),
            "est_cov_from_coarse": bool(est_cov and coarse_to_fine),
            "cov_init": cov0,
            "cov_est": cov_est,
            "mean_abs_W": float(np.mean(np.abs(Ws))) if Ws else float("nan"),
            "nested_fallback": nested_fallback,
        },
    }
