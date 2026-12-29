"""MML-EM fit for SCRM-hf / SCRM-hfr (factorized P(s|γ) P(key|s,θ), key∈{h,r})."""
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
from estimators.scrm_h.models_f import make_l2f_specs


def fit_scrm_hf(
    P: int,
    N: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence,
    response_index: np.ndarray,
    *,
    key_mode: str = "h",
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
    del N
    accel = normalize_accel(accelerate)
    key_mode = str(key_mode).lower()
    response_index = np.asarray(response_index, dtype=np.int64, order="C")
    specs = make_l2f_specs(m_design, n_design, state_design, key_mode=key_mode)
    model_name = "SCRM-hf" if key_mode == "h" else "SCRM-hfr"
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
        model=model_name,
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
    out["model"] = model_name
    out["specs"] = specs
    out["modelfit"] = mf
    out["technical"] = {
        "param_mode": f"factor_P_s_times_P_{key_mode}_given_s",
        "key_mode": key_mode,
        "coarse_to_fine": False,
        "accelerate": accel,
        "accel_count": int(mf.get("accel_count", tech_src.get("accel_count", 0))),
        "stop_reason": str(mf.get("stop_reason", "")),
        "converged": bool(mf.get("converged", False)),
        "K": int(K),
    }
    return out


def fit_scrm_hfr(*args, **kwargs) -> Dict[str, Any]:
    kwargs["key_mode"] = "r"
    return fit_scrm_hf(*args, **kwargs)
