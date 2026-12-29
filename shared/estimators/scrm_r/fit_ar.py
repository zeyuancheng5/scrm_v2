"""MML-EM fit for SCRM-r (direct monotone sum-zero A/R)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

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
from estimators.scrm_r.models_ar import make_scrm_r_specs


def fit_scrm_r_ar(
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
    r_soft_lambda: float = 0.0,
    r_soft_scale_by_P: bool = True,
    relax_s_items: Optional[Sequence[int]] = None,
    relax_r_items: Optional[Sequence[int]] = None,
    stable_iter: int = 1,
    require_both_criteria: bool = False,
    stable_min_hits: int = 1,
    parameter_change_only: bool = True,
) -> Dict[str, Any]:
    """
    SCRM-r MML-EM.

    r_soft_lambda :
        If > 0, R-channel increments use hinge-square MAP prior
        (u_R free, penalty λ₀·[min(0,u)]² with optional P scaling).
        A_s stays hard monotone. λ₀=0 recovers standard SCRM-r.

    relax_s_items, relax_r_items :
        Optional 1-based item numbers whose complete $s$- or $r$-channel
        increment sequence is estimated without nonnegativity bounds. By
        default no items are relaxed. Zero-sum constraints remain in place.

    est_cov :
        If True, estimate Corr(γ,θ) from the first coarse-stage cycle by
        maximizing the expected latent-normal log density. GH nodes remain
        fixed within each stage and the current correlation updates their
        prior weights. If False, keep both the covariance and prior weights
        fixed. The coarse-to-fine schedule is otherwise identical.
    """
    del N
    accel = normalize_accel(accelerate)
    response_index = np.asarray(response_index, dtype=np.int64, order="C")
    if r_soft_lambda > 0.0 and relax_r_items is not None and len(relax_r_items) > 0:
        raise ValueError("relax_r_items cannot be combined with r_soft_lambda > 0")
    specs = make_scrm_r_specs(
        m_design,
        n_design,
        state_design,
        r_soft_lambda=r_soft_lambda,
        r_soft_scale_by_P=r_soft_scale_by_P,
        relax_s_items=relax_s_items,
        relax_r_items=relax_r_items,
    )
    relaxed_s = [index + 1 for index, spec in enumerate(specs) if spec.s_unrestricted_increment_indices]
    relaxed_r = [index + 1 for index, spec in enumerate(specs) if spec.r_unrestricted_increment_indices]
    if params_init is not None:
        params = [np.asarray(p, dtype=np.float64).copy() for p in params_init]
    else:
        params = [
            sp.init_param(response_index[:, i], kickoff_point) for i, sp in enumerate(specs)
        ]

    cov0 = float(np.clip(cov_init, -0.99, 0.99))
    fine_cap = int(max_iter_fine)
    single_cap = int(max_iter_single)
    coarse_stage_used = bool(coarse_to_fine)
    if coarse_to_fine:
        params, ll_c, _, _, tech_c = _em_loop_cached(
            specs, params, response_index, K_coarse,
            max_iter=max_iter_coarse, protect_iter=protect_coarse,
            tol_nll=tol_nll, tol_change=tol_change_coarse,
            mstep_maxiter=mstep_maxiter_coarse, verbose=verbose,
            accelerate=accel, accel_min_iter=accel_min_iter,
            cov=cov0, est_cov=est_cov,
                stable_iter=stable_iter,
                require_both_criteria=require_both_criteria,
                stable_min_hits=stable_min_hits,
                parameter_change_only=parameter_change_only,
        )
        cov_fine_init = float(tech_c.get("cov", cov0)) if est_cov else cov0
        params, mml_LL, theta_s, theta_h, tech_f = _em_loop_cached(
            specs, params, response_index, K_fine,
            max_iter=fine_cap, protect_iter=protect_fine,
            tol_nll=tol_nll, tol_change=tol_change_fine,
            mstep_maxiter=mstep_maxiter_fine, verbose=verbose,
            accelerate=accel, accel_min_iter=accel_min_iter,
            cov=cov_fine_init, est_cov=est_cov,
            stable_iter=stable_iter,
            require_both_criteria=require_both_criteria,
            stable_min_hits=stable_min_hits,
            parameter_change_only=parameter_change_only,
        )
    else:
        ll_c = float("nan")
        tech_c = {"itertime": 0, "accel_count": 0, "stop_reason": "skipped", "converged": True}
        params, mml_LL, theta_s, theta_h, tech_f = _em_loop_cached(
            specs, params, response_index, K_fine,
            max_iter=single_cap, protect_iter=protect_fine,
            tol_nll=tol_nll, tol_change=tol_change_fine,
            mstep_maxiter=mstep_maxiter_fine, verbose=verbose,
            accelerate=accel, accel_min_iter=accel_min_iter,
            cov=cov0, est_cov=est_cov,
            stable_iter=stable_iter,
            require_both_criteria=require_both_criteria,
            stable_min_hits=stable_min_hits,
            parameter_change_only=parameter_change_only,
        )

    cov_est = float(tech_f.get("cov", cov0))
    stop_reason = str(tech_f["stop_reason"])
    converged = bool(tech_f["converged"])
    param_count = sum(sp.n_free() for sp in specs) + int(bool(est_cov))
    n_iter = int(tech_c.get("itertime", 0)) + int(tech_f["itertime"])
    modelfit = {
        "LogLik": mml_LL,
        "-2LL": -2 * mml_LL,
        "AIC": -2 * mml_LL + 2 * param_count,
        "BIC": -2 * mml_LL + np.log(P) * param_count,
        "CAIC": -2 * mml_LL + param_count * (np.log(P) + 1),
        "param_count": param_count,
        "converged": bool(converged),
        "stop_reason": stop_reason,
        "n_iter": n_iter,
        "last_nll_rate": float(tech_f["last_nll_rate"]),
        "last_param_change": float(tech_f["last_param_change"]),
    }
    return {
        "params": params,
        "specs": specs,
        "model": "SCRM-r",
        "modelfit": modelfit,
        "cov_est": cov_est,
        "theta_s": theta_s,
        "theta_h": theta_h,
        "nested_reference": None,
        "technical": {
            "rho_nonneg": False,
            "a_nonneg": False,
            "polarity_flip_gamma": False,
            "polarity_flip_theta": False,
            "polarity_theta_disabled": True,
            "polarity_gamma_disabled": True,
            "param_mode": "direct_AR_sumzero_selective" if (relaxed_s or relaxed_r) else "direct_AR_sumzero",
            "relax_s_items": relaxed_s,
            "relax_r_items": relaxed_r,
            "r_soft_lambda": float(r_soft_lambda),
            "r_soft_scale_by_P": bool(r_soft_scale_by_P),
            "ll_coarse": ll_c,
            "accelerate": accel,
            "accel_count": int(tech_c.get("accel_count", 0)) + int(tech_f.get("accel_count", 0)),
            "stop_reason": modelfit["stop_reason"],
            "converged": modelfit["converged"],
            "itertime_coarse": int(tech_c.get("itertime", 0)),
            "itertime_fine": int(tech_f["itertime"]),
            "coarse_converged": bool(tech_c.get("converged", False)),
            "coarse_stop_reason": str(tech_c.get("stop_reason", "")),
            "K_coarse": int(K_coarse),
            "K_fine": int(K_fine),
            "coarse_to_fine": bool(coarse_to_fine),
            "coarse_stage_used": coarse_stage_used,
            "gh_nested_aligned": False,
            "est_cov_from_coarse": bool(est_cov),
            "cov_after_coarse": float(tech_c.get("cov", cov0)),
            "est_cov": bool(est_cov),
            "quadrature_mode": str(
                tech_f.get("quadrature_mode", "fixed_nodes_reweighted_prior")
            ),
            "rho_mstep": str(
                tech_f.get("rho_mstep", "expected_latent_logdensity")
                if est_cov
                else "fixed"
            ),
            "cov_init": cov0,
            "cov_est": cov_est,
            "max_iter_fine_used": int(fine_cap if coarse_to_fine else single_cap),
            "stable_iter": int(stable_iter),
            "stable_min_hits": int(stable_min_hits),
            "require_both_criteria": bool(require_both_criteria),
            "parameter_change_only": bool(parameter_change_only),
            "rho_change_included": bool(est_cov),
            "nested_fallback": False,
            "free_rho_valid": True,
            "stop_reason_em": str(tech_f["stop_reason"]),
            "LL_list": list(tech_f.get("LL_list", [])),
            "change_list": list(tech_f.get("change_list", [])),
            "LL_list_coarse": list(tech_c.get("LL_list", [])),
            "change_list_coarse": list(tech_c.get("change_list", [])),
            "cov_list_coarse": list(tech_c.get("cov_list", [])),
            "cov_list_fine": list(tech_f.get("cov_list", [])),
            "item_change_list_coarse": list(tech_c.get("item_change_list", [])),
            "item_change_list_fine": list(tech_f.get("item_change_list", [])),
            "rho_change_list_coarse": list(tech_c.get("rho_change_list", [])),
            "rho_change_list_fine": list(tech_f.get("rho_change_list", [])),
        },
    }
