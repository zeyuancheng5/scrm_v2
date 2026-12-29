"""Shared independent M0 and free-rho M1 fits for nested comparison."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from config import SCRM_M1_INITIAL_ATTEMPTS, SCRM_M1_MAX_ATTEMPTS

NESTED_LL_ABS_TOL = 1e-6
NESTED_LL_REL_TOL = 1e-5


def nested_ll_tolerance(ll0: float) -> float:
    """Numerical tolerance for the nested inequality ell(M1) >= ell(M0)."""
    return max(
        NESTED_LL_ABS_TOL,
        NESTED_LL_REL_TOL * abs(float(ll0)),
    )


def m1_cov_inits(max_attempts: int, rng: np.random.Generator) -> List[float]:
    """The final protocol uses one deterministic free-rho start at zero."""
    del max_attempts, rng
    return [0.0]


def is_fit_converged(fit: Dict[str, Any]) -> bool:
    mf = fit.get("modelfit", {})
    tech = fit.get("technical", {})
    return bool(mf.get("converged", tech.get("converged", False)))


def fit_m1_from_m0(
    fit_fn: Callable[..., Dict[str, Any]],
    fit_m0: Dict[str, Any],
    ll0: float,
    fit_kwargs: Dict[str, Any],
    *,
    max_attempts: int = SCRM_M1_MAX_ATTEMPTS,
    m1_seed: int = 0,
    require_m0_converged: bool = False,
    use_m0_params: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Fit M1 independently from the same default item initialization as M0.

    M1 uses one start at rho=0 and follows its own complete coarse-to-fine path.
    The converged solution is then checked against M0 for nested comparison.
    """
    m0_converged = is_fit_converged(fit_m0)
    params_init_base = (
        [np.asarray(p, dtype=np.float64).copy() for p in fit_m0["params"]]
        if use_m0_params
        else None
    )
    rng = np.random.default_rng(int(m1_seed))
    cov_inits = m1_cov_inits(max_attempts, rng)
    initial_attempts = min(int(SCRM_M1_INITIAL_ATTEMPTS), len(cov_inits))

    best_fit: Dict[str, Any] | None = None
    best_ll = -np.inf
    best_attempt = -1
    best_converged_fit: Dict[str, Any] | None = None
    best_converged_ll = -np.inf
    best_converged_attempt = -1
    n_converged = 0
    n_nested_ok = 0
    n_ll_fail = 0
    last_fit: Dict[str, Any] | None = None
    attempts_run = 0
    attempt_records: List[Dict[str, Any]] = []
    nested_tol = nested_ll_tolerance(ll0)

    if require_m0_converged and not m0_converged:
        mf0 = fit_m0.get("modelfit", {})
        tech0 = fit_m0.get("technical", {})
        summary = {
            "m1_attempts": 0,
            "m1_initial_attempts": int(initial_attempts),
            "m1_max_attempts": int(len(cov_inits)),
            "m1_rescue_expanded": 0,
            "m1_best_attempt": -1,
            "m1_n_converged": 0,
            "m1_n_nested_ok": 0,
            "m1_n_ll_fail": 0,
            "m1_fit_valid": 0,
            "m0_converged": 0,
            "LogLik_M0": float(ll0),
            "m1_nested_ll_tolerance": float(nested_tol),
            "m1_raw_LogLik": float("nan"),
            "m1_raw_ll_gap": float("nan"),
            "m1_comparison_LogLik": float("nan"),
            "m1_ll_clamped": 0,
            "m1_use_m0_params": int(use_m0_params),
            "stop_reason": "m0_not_converged",
            "m0_stop_reason": str(mf0.get("stop_reason", tech0.get("stop_reason", ""))),
        }
        return fit_m0, summary

    for attempt, cov_init in enumerate(cov_inits):
        attempts_run += 1
        params_init = (
            [np.asarray(p, dtype=np.float64).copy() for p in params_init_base]
            if params_init_base is not None
            else None
        )
        fit = fit_fn(
            params_init=params_init,
            cov_init=float(np.clip(cov_init, -0.99, 0.99)),
            est_cov=True,
            verbose=False,
            **fit_kwargs,
        )
        last_fit = fit
        ll = float(fit["modelfit"]["LogLik"])
        mf = fit.get("modelfit", {})
        attempt_records.append(
            {
                "attempt": int(attempt),
                "rho_init": float(cov_init),
                "rho_hat": float(fit.get("cov_est", float("nan"))),
                "LogLik": ll,
                "converged": int(is_fit_converged(fit)),
                "stop_reason": str(mf.get("stop_reason", "")),
                "n_iter": int(mf.get("n_iter", 0)),
                "last_param_change": float(mf.get("last_param_change", float("nan"))),
            }
        )
        if not is_fit_converged(fit):
            continue
        n_converged += 1
        if ll > best_converged_ll:
            best_converged_ll = ll
            best_converged_fit = fit
            best_converged_attempt = attempt
        if ll < ll0 - nested_tol:
            n_ll_fail += 1
            continue
        n_nested_ok += 1
        if ll > best_ll:
            best_ll = ll
            best_fit = fit
            best_attempt = attempt
        if attempts_run == initial_attempts and best_fit is not None:
            break

    m1_fit_valid = int(best_fit is not None)
    fit_out = best_fit if best_fit is not None else (best_converged_fit or last_fit)
    assert fit_out is not None
    raw_ll = best_ll if best_fit is not None else best_converged_ll
    raw_gap = raw_ll - ll0 if np.isfinite(raw_ll) else float("nan")
    ll_clamped = int(m1_fit_valid and raw_ll < ll0)
    comparison_ll = max(raw_ll, ll0) if m1_fit_valid else float("nan")

    summary: Dict[str, Any] = {
        "m1_attempts": int(attempts_run),
        "m1_initial_attempts": int(initial_attempts),
        "m1_max_attempts": int(len(cov_inits)),
        "m1_rescue_expanded": int(attempts_run > initial_attempts),
        "m1_best_attempt": int(best_attempt),
        "m1_n_converged": int(n_converged),
        "m1_n_nested_ok": int(n_nested_ok),
        "m1_n_ll_fail": int(n_ll_fail),
        "m1_fit_valid": m1_fit_valid,
        "m0_converged": int(m0_converged),
        "LogLik_M0": float(ll0),
        "m1_nested_ll_tolerance": float(nested_tol),
        "m1_raw_LogLik": float(raw_ll),
        "m1_raw_ll_gap": float(raw_gap),
        "m1_comparison_LogLik": float(comparison_ll),
        "m1_ll_clamped": int(ll_clamped),
        "m1_best_converged_attempt": int(best_converged_attempt),
        "m1_attempt_records": attempt_records,
        "m1_use_m0_params": int(use_m0_params),
    }
    if not m1_fit_valid:
        if n_converged == 0:
            summary["stop_reason"] = "m1_no_converged_attempt"
        elif n_ll_fail == n_converged:
            summary["stop_reason"] = "m1_ll_below_m0"
        else:
            summary["stop_reason"] = "m1_nested_fit_failed"
    return fit_out, summary


def nested_pair_valid(m0_summary: Dict[str, Any], m1_summary: Dict[str, Any]) -> bool:
    """Both M0 converged and M1 passed nested likelihood gate."""
    if not int(m0_summary.get("m0_converged", 0)):
        return False
    return bool(int(m1_summary.get("m1_fit_valid", 0)))
