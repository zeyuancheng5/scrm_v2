"""MML-EM fit for SCRM-h (direct monotone sum-zero A/C)."""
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
    MAX_ITER_FINE_EST_COV,
    MAX_ITER_SINGLE,
    MAX_ITER_SINGLE_EST_COV,
    MSTEP_MAXITER_FINE,
    PROTECT_COARSE,
    PROTECT_FINE,
    TOL_CHANGE,
    TOL_NLL,
    normalize_accel,
)
from estimators.scrm_h.em import fit_mml_em
from estimators.scrm_h.models_ar import make_scrm_h_specs


def fit_scrm_h(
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
    max_iter_coarse: int = MAX_ITER_COARSE,
    max_iter_fine: int = MAX_ITER_FINE,
    max_iter_single: int = MAX_ITER_SINGLE,
    protect_coarse: int = PROTECT_COARSE,
    protect_fine: int = PROTECT_FINE,
    tol_nll: float = TOL_NLL,
    tol_change: float = TOL_CHANGE,
    mstep_maxiter: int = MSTEP_MAXITER_FINE,
    accelerate: str = ACCELERATE,
    accel_min_iter: int = ACCEL_MIN_ITER,
    stable_iter: int = 1,
    require_both_criteria: bool = False,
    stable_min_hits: int = 1,
    parameter_change_only: bool = True,
    kickoff_point: float = KICKOFF_POINT,
    verbose: bool = False,
    params_init: Optional[Sequence[np.ndarray]] = None,
    cov_init: float = 0.0,
    est_cov: bool = False,
) -> Dict[str, Any]:
    """
    Final simulation protocol: fixed 30-iteration K=11 coarse stage followed by
    K=31 fine EM for both fixed- and free-correlation fits.

    est_cov :
        If True, estimate Corr(γ,θ) from the first coarse-grid EM cycle by
        maximizing the expected latent-normal log density. Node locations stay
        fixed within each stage and the updated correlation changes prior weights.
    """
    del N
    accel = normalize_accel(accelerate)
    response_index = np.asarray(response_index, dtype=np.int64, order="C")
    specs = make_scrm_h_specs(m_design, n_design, state_design)
    fine_cap = int(max_iter_fine)
    single_cap = int(max_iter_single)
    if est_cov and fine_cap <= MAX_ITER_FINE:
        fine_cap = int(MAX_ITER_FINE_EST_COV)
    if est_cov and single_cap <= MAX_ITER_SINGLE:
        single_cap = int(MAX_ITER_SINGLE_EST_COV)
    if params_init is None:
        params_init = [
            sp.init_param(response_index[:, i], kickoff_point)
            for i, sp in enumerate(specs)
        ]
    else:
        params_init = [np.asarray(p, dtype=np.float64).copy() for p in params_init]
    coarse = None
    coarse_used = bool(coarse_to_fine)
    if coarse_used:
        coarse = fit_mml_em(
            P,
            len(m_design),
            m_design,
            n_design,
            state_design,
            response_index,
            model="SCRM-h",
            specs=specs,
            params_init=params_init,
            K=K_coarse,
            est_cov=bool(est_cov),
            cov_init=float(cov_init),
            max_iter=int(max_iter_coarse),
            protect_iter=int(protect_coarse),
            tol_nll=tol_nll,
            tol_change=tol_change,
            mstep_maxiter=mstep_maxiter,
            verbose=verbose,
            accelerate=accel,
            accel_min_iter=accel_min_iter,
            stable_iter=stable_iter,
            require_both_criteria=require_both_criteria,
            stable_min_hits=stable_min_hits,
            parameter_change_only=parameter_change_only,
        )
        params_init = [np.asarray(p, dtype=np.float64).copy() for p in coarse["params"]]
        cov_fine_init = float(coarse.get("cov_est", cov_init)) if est_cov else float(cov_init)
    else:
        cov_fine_init = float(cov_init)
    iter_cap = fine_cap if coarse_to_fine else single_cap
    out = fit_mml_em(
        P,
        len(m_design),
        m_design,
        n_design,
        state_design,
        response_index,
        model="SCRM-h",
        specs=specs,
        params_init=params_init,
        K=K_fine,
        est_cov=bool(est_cov),
        cov_init=cov_fine_init,
        max_iter=iter_cap,
        protect_iter=protect_fine,
        tol_nll=tol_nll,
        tol_change=tol_change,
        mstep_maxiter=mstep_maxiter,
        verbose=verbose,
        accelerate=accel,
        accel_min_iter=accel_min_iter,
        stable_iter=stable_iter,
        require_both_criteria=require_both_criteria,
        stable_min_hits=stable_min_hits,
        parameter_change_only=parameter_change_only,
    )
    mf = dict(out["modelfit"])
    tech_src = out.get("technical", {})
    tech_coarse = coarse.get("technical", {}) if coarse is not None else {}
    mf["n_iter"] = int(tech_coarse.get("itertime", 0)) + int(tech_src.get("itertime", 0))
    cov_est = float(out.get("cov_est", cov_init))
    stop_reason = str(mf.get("stop_reason", ""))
    converged = bool(mf.get("converged", False))
    out["model"] = "SCRM-h"
    out["modelfit"] = mf
    out["cov_est"] = cov_est
    out["nested_reference"] = None
    out["technical"] = {
        "param_mode": "direct_AR_sumzero",
        "coarse_to_fine": bool(coarse_to_fine),
        "coarse_stage_used": coarse_used,
        "accelerate": accel,
        "accel_count": int(mf.get("accel_count", tech_src.get("accel_count", 0))),
        "stop_reason": stop_reason,
        "converged": bool(converged),
        "K_coarse": int(K_coarse),
        "K_fine": int(K_fine),
        "est_cov": bool(est_cov),
        "est_cov_from_coarse": bool(est_cov and coarse_used),
        "cov_init": float(cov_init),
        "cov_after_coarse": float(coarse.get("cov_est", cov_init)) if coarse is not None else float(cov_init),
        "cov_est": float(cov_est),
        "max_iter_coarse_used": int(max_iter_coarse if coarse_used else 0),
        "max_iter_fine_used": int(iter_cap),
        "itertime_coarse": int(tech_coarse.get("itertime", 0)),
        "itertime_fine": int(tech_src.get("itertime", 0)),
        "stable_iter": int(stable_iter),
        "stable_min_hits": int(stable_min_hits),
        "require_both_criteria": bool(require_both_criteria),
        "parameter_change_only": bool(parameter_change_only),
        "rho_change_included": bool(est_cov),
        "quadrature_mode": str(tech_src.get("quadrature_mode", "fixed_nodes_reweighted_prior")),
        "rho_mstep": str(tech_src.get("rho_mstep", "expected_latent_logdensity")),
        "nested_fallback": False,
        "free_rho_valid": True,
        "stop_reason_em": str(tech_src.get("stop_reason", mf.get("stop_reason", ""))),
        "LL_list_coarse": list(tech_coarse.get("LL_list", [])),
        "change_list_coarse": list(tech_coarse.get("change_list", [])),
        "cov_list_coarse": list(tech_coarse.get("cov_list", [])),
        "item_change_list_coarse": list(tech_coarse.get("item_change_list", [])),
        "rho_change_list_coarse": list(tech_coarse.get("rho_change_list", [])),
        "LL_list": list(tech_src.get("LL_list", [])),
        "change_list": list(tech_src.get("change_list", [])),
        "cov_list_fine": list(tech_src.get("cov_list", [])),
        "item_change_list_fine": list(tech_src.get("item_change_list", [])),
        "rho_change_list_fine": list(tech_src.get("rho_change_list", [])),
    }
    return out
