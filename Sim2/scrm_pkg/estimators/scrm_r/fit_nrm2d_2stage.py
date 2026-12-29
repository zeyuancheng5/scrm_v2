"""MML-EM fit for Unrestricted 2D-NRM with coarse-to-fine quadrature and optional rho.

与 ``fit_nrm2d.py`` 的唯一区别是**调度**与**潜相关**两条：
  - 粗网格 K_coarse（默认 11）先跑固定 max_iter_coarse 步（与 SCRM 族完全一致）；
  - 细网格 K_fine（默认 31）承接粗网格解继续跑，收敛判据仍是"参数变化 < tol_change"；
  - est_cov=True 时按 ``_em_loop_cached`` 的既有机制估 Corr(gamma, theta)，节点固定、
    每次 E 步前用当前 rho 给同一套固定网格重新加权。

题目侧参数化、识别约束、M 步（密集 X + L-BFGS-B）与停机阈值一律沿用原实现。
"""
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
from estimators.scrm_r.models_nrm2d import make_nrm2d_unrestricted_specs


def fit_nrm2d_unrestricted_2stage(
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
    cov_init: float = 0.0,
    est_cov: bool = False,
    stable_iter: int = 1,
    require_both_criteria: bool = False,
    stable_min_hits: int = 1,
    parameter_change_only: bool = True,
) -> Dict[str, Any]:
    """Fit unrestricted 2D-NRM with SCRM-style coarse-to-fine grid and optional rho."""
    del N
    accel = normalize_accel(accelerate)
    response_index = np.asarray(response_index, dtype=np.int64, order="C")
    specs = make_nrm2d_unrestricted_specs(m_design, n_design, state_design)

    if params_init is not None:
        params = [np.asarray(p, dtype=np.float64).copy() for p in params_init]
    else:
        params = [sp.init_param(response_index[:, i], kickoff_point) for i, sp in enumerate(specs)]

    cov0 = float(np.clip(cov_init, -0.99, 0.99))
    if coarse_to_fine:
        params, ll_c, _, _, tech_c = _em_loop_cached(
            specs, params, response_index, int(K_coarse),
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
            specs, params, response_index, int(K_fine),
            max_iter=max_iter_fine, protect_iter=protect_fine,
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
            specs, params, response_index, int(K_fine),
            max_iter=max_iter_fine, protect_iter=protect_fine,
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
    param_count = int(sum(sp.n_free() for sp in specs)) + int(bool(est_cov))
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
        "model": "2D-NRM (unrestricted, 2-stage)",
        "modelfit": modelfit,
        "cov_est": cov_est,
        "theta_s": theta_s,
        "theta_h": theta_h,
        "technical": {
            "quadrature": f"{K_coarse} -> {K_fine}" if coarse_to_fine else f"{K_fine}",
            "K_coarse": int(K_coarse),
            "K_fine": int(K_fine),
            "coarse_to_fine": bool(coarse_to_fine),
            "est_cov": bool(est_cov),
            "cov": cov_est,
            "cov_list": tech_f.get("cov_list", []),
            "LL_list": tech_f.get("LL_list", []),
            "itertime_coarse": int(tech_c.get("itertime", 0)),
            "itertime_fine": int(tech_f["itertime"]),
            "stop_reason": modelfit["stop_reason"],
            "converged": modelfit["converged"],
            "tol_change": float(tol_change_fine),
            "mstep_maxiter": int(mstep_maxiter_fine),
            "accelerate": accel,
        },
    }
