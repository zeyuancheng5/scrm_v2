"""One entry point for the four estimated models, all on the same protocol.

Every model uses the frozen grid from ``protocol_sim2``:

    SCRM         coarse-to-fine Gauss-Hermite K = 11 -> 31, rho fixed at 0
    SCRM-h       coarse-to-fine Gauss-Hermite K = 11 -> 31, rho fixed at 0
    SCRM-Linear  coarse-to-fine Gauss-Hermite K = 11 -> 31, rho fixed at 0
    2D-NRM(unr)  coarse-to-fine Gauss-Hermite K = 11 -> 31, rho fixed at 0

rho is fixed at 0 in every model because the DGP draws (gamma, theta) independently
(``config_sim2.DGP_RHO_TRUE = 0``).  Leaving the SCRM family free to estimate rho
would give the nuisance correlation room to absorb structural misfit: on the local
reference replication SCRM-h drifted to rho = -0.654 against a true value of 0.

The 2D-NRM is fitted *unrestricted*: each answer state gets its own two
discriminations, so it is the saturated competitor.  Its person scores are
returned in their own orientation; no rotation toward (s, r) is applied here.
"""
from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np

import paths  # noqa: F401  (vendored estimators on sys.path)
import protocol_sim2 as PR

from estimators.scrm_r.fit_ar import fit_scrm_r_ar
from estimators.scrm_r.fit_linear import fit_scrm_linear
from estimators.scrm_r.fit_nrm2d_2stage import fit_nrm2d_unrestricted_2stage
from estimators.scrm_h.fit_ar import fit_scrm_h

MODEL_SCRM = "SCRM"
MODEL_SCRM_H = "SCRM-h"
MODEL_LINEAR = "SCRM-Linear"
MODEL_NRM = "2D-NRM(unr)"

# Family label used by the native-backend shim: SCRM / SCRM-Linear / 2D-NRM all go
# through ``estimators.scrm_r.fit._em_loop_cached``, SCRM-h has its own EM loop.
_FAMILY = {
    MODEL_SCRM: "SCRM",
    MODEL_SCRM_H: "SCRM-h",
    MODEL_LINEAR: "SCRM-Linear",
    MODEL_NRM: "2D-NRM",
}


def _native_shim_for(model: str):
    """Return the C-backend shim for ``model``, or None on the pure-Python path.

    Raises when ``SIM2_NATIVE=1`` but no library is loadable, so a mis-configured
    server run stops at the first task instead of producing Python-path numbers
    that are labelled as native.
    """
    backend = PR.BACKEND
    if backend != "native-c":
        return None
    import native  # vendored: scrm_pkg/native

    native.resolve_backend(strict=True)          # refuses to continue if unloadable
    return native.NativeShim(_FAMILY[model], nthreads=native.native_threads())


def _with_backend(model: str, fn):
    """Run ``fn`` with the C backend swapped in when enabled, else plain Python."""
    shim = _native_shim_for(model)
    if shim is None:
        return fn()
    import native

    with native.native_path(_FAMILY[model], shim):
        return fn()


def _fit_scrm(P, N, m_design, n_design, state_design, resp):
    return fit_scrm_r_ar(
        P, N, m_design, n_design, state_design, resp,
        K_coarse=PR.SCRM_K_COARSE,
        K_fine=PR.SCRM_K_FINE,
        coarse_to_fine=PR.SCRM_COARSE_TO_FINE,
        max_iter_coarse=PR.SCRM_MAX_ITER_COARSE,
        max_iter_fine=PR.SCRM_MAX_ITER_FINE,
        max_iter_single=PR.SCRM_MAX_ITER_FINE,
        tol_nll=PR.SCRM_TOL_NLL,
        tol_change_coarse=PR.SCRM_TOL_CHANGE,
        tol_change_fine=PR.SCRM_TOL_CHANGE,
        mstep_maxiter_coarse=PR.SCRM_MSTEP_MAXITER,
        mstep_maxiter_fine=PR.SCRM_MSTEP_MAXITER,
        est_cov=PR.SCRM_EST_COV,
        cov_init=PR.SCRM_COV_INIT,
        accelerate="none",
        verbose=False,
    )


def _fit_scrm_h(P, N, m_design, n_design, state_design, resp):
    return fit_scrm_h(
        P, N, m_design, n_design, state_design, resp,
        K_coarse=PR.SCRM_K_COARSE,
        K_fine=PR.SCRM_K_FINE,
        coarse_to_fine=PR.SCRM_COARSE_TO_FINE,
        max_iter_coarse=PR.SCRM_MAX_ITER_COARSE,
        max_iter_fine=PR.SCRM_MAX_ITER_FINE,
        max_iter_single=PR.SCRM_MAX_ITER_FINE,
        tol_nll=PR.SCRM_TOL_NLL,
        tol_change=PR.SCRM_TOL_CHANGE,
        mstep_maxiter=PR.SCRM_MSTEP_MAXITER,
        est_cov=PR.SCRM_EST_COV,
        cov_init=PR.SCRM_COV_INIT,
        accelerate="none",
        verbose=False,
    )


def _fit_linear(P, N, m_design, n_design, state_design, resp):
    return fit_scrm_linear(
        P, N, m_design, n_design, state_design, resp,
        K_coarse=PR.SCRM_K_COARSE,
        K_fine=PR.SCRM_K_FINE,
        coarse_to_fine=PR.SCRM_COARSE_TO_FINE,
        max_iter_coarse=PR.SCRM_MAX_ITER_COARSE,
        max_iter_fine=PR.SCRM_MAX_ITER_FINE,
        max_iter_single=PR.SCRM_MAX_ITER_FINE,
        tol_nll=PR.SCRM_TOL_NLL,
        tol_change_coarse=PR.SCRM_TOL_CHANGE,
        tol_change_fine=PR.SCRM_TOL_CHANGE,
        mstep_maxiter_coarse=PR.SCRM_MSTEP_MAXITER,
        mstep_maxiter_fine=PR.SCRM_MSTEP_MAXITER,
        est_cov=PR.SCRM_EST_COV,
        cov_init=PR.SCRM_COV_INIT,
        accelerate="none",
        verbose=False,
    )


def _fit_nrm(P, N, m_design, n_design, state_design, resp):
    return fit_nrm2d_unrestricted_2stage(
        P, N, m_design, n_design, state_design, resp,
        K_coarse=PR.NRM_K_COARSE,
        K_fine=PR.NRM_K_FINE,
        coarse_to_fine=PR.NRM_COARSE_TO_FINE,
        max_iter_coarse=PR.NRM_MAX_ITER_COARSE,
        max_iter_fine=PR.NRM_MAX_ITER_FINE,
        tol_nll=PR.NRM_TOL_NLL,
        tol_change_coarse=PR.NRM_TOL_CHANGE,
        tol_change_fine=PR.NRM_TOL_CHANGE,
        mstep_maxiter_coarse=PR.NRM_MSTEP_MAXITER,
        mstep_maxiter_fine=PR.NRM_MSTEP_MAXITER,
        est_cov=PR.NRM_EST_COV,
        cov_init=PR.NRM_COV_INIT,
        accelerate="none",
        verbose=False,
    )


_FITTERS = {
    MODEL_SCRM: _fit_scrm,
    MODEL_SCRM_H: _fit_scrm_h,
    MODEL_LINEAR: _fit_linear,
    MODEL_NRM: _fit_nrm,
}


def supported_models() -> tuple:
    return tuple(_FITTERS)


def fit_model(
    model: str,
    P: int,
    N: int,
    m_design,
    n_design,
    state_design,
    response_index,
    *,
    raise_on_error: bool = False,
) -> Dict[str, Any]:
    """Fit one model on one replication.

    Returns a normalised record::

        {model, converged, stop_reason, n_iter, rho, quad, q,
         neg2LL, AIC, BIC, CAIC, runtime_sec,
         theta (P,2), params (list), specs, pack, error}
    """
    fn = _FITTERS.get(model)
    if fn is None:
        raise KeyError(f"unknown model {model!r}; have {supported_models()}")

    t0 = time.perf_counter()
    try:
        pack = _with_backend(
            model,
            lambda: fn(P, N, m_design, n_design, state_design, response_index),
        )
    except Exception as exc:  # noqa: BLE001
        if raise_on_error:
            raise
        return {
            "model": model,
            "ok": 0,
            "converged": False,
            "error": f"{type(exc).__name__}: {exc}"[:400],
            "runtime_sec": round(time.perf_counter() - t0, 3),
            "theta": None,
            "params": None,
            "specs": None,
            "pack": None,
        }

    mf = dict(pack["modelfit"])
    theta = np.column_stack([
        np.asarray(pack["theta_s"], dtype=np.float64),
        np.asarray(pack["theta_h"], dtype=np.float64),
    ])
    tech = pack.get("technical", {}) or {}
    return {
        "model": model,
        "ok": 1,
        "converged": bool(mf.get("converged", False)),
        "stop_reason": str(mf.get("stop_reason", tech.get("stop_reason", ""))),
        "n_iter": int(mf.get("n_iter", tech.get("itertime_fine", 0))),
        "loglik": float(mf["LogLik"]),
        "neg2LL": float(mf["-2LL"]),
        "AIC": float(mf["AIC"]),
        "BIC": float(mf["BIC"]),
        "CAIC": float(mf["CAIC"]),
        "q": int(mf["param_count"]),
        "rho": float(pack.get("cov_est", 0.0)),
        "est_cov": bool(PR.NRM_EST_COV if model == MODEL_NRM else PR.SCRM_EST_COV),
        "backend": PR.BACKEND,
        "quadrature": str(tech.get("quadrature", f"{PR.SCRM_K_COARSE} -> {PR.SCRM_K_FINE}")),
        "theta": theta,
        "params": pack.get("params"),
        "specs": pack.get("specs"),
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "error": "",
    }
