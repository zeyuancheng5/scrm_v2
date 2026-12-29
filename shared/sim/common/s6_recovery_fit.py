"""S6 dual fit: fixed-rho M0 and independently initialized free-rho M1."""
from __future__ import annotations

import time
from typing import Any, Dict, Sequence, Tuple

import numpy as np
from scipy.stats import chi2

from estimators.scrm_r.fit_ar import fit_scrm_r_ar
from protocol.metrics import corr
from sim.common.fit_convergence import convergence_from_fit
from sim.common.scrm_nested_fit import (
    fit_m1_from_m0,
    is_fit_converged,
    nested_ll_tolerance,
    nested_pair_valid,
)
from sim.dgp.dgp_scrm_r_ar import align_scrm_r_estimate, loading_metrics_ar
from sim.sparse import rare_item_fraction


def s6_rep_valid(meta: dict) -> bool:
    from sim.common.fit_convergence import rep_complete

    return rep_complete(meta) and int(meta.get("nested_lrt_valid", 0)) == 1


def _fit_kwargs(
    P: int,
    m_design,
    n_design,
    state_design,
    response_index,
) -> dict:
    return {
        "P": P,
        "N": len(m_design),
        "m_design": m_design,
        "n_design": n_design,
        "state_design": state_design,
        "response_index": response_index,
        "K_coarse": 11,
        "K_fine": 31,
        "coarse_to_fine": True,
        "max_iter_coarse": 30,
        "protect_coarse": 30,
        "stable_iter": 1,
        "require_both_criteria": False,
        "stable_min_hits": 1,
        "parameter_change_only": True,
        "max_iter_fine": 500,
        "max_iter_single": 500,
    }


def _fit_m0(
    P: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence,
    response_index: np.ndarray,
    true_gamma: np.ndarray,
    true_theta: np.ndarray,
    true_params: Sequence[np.ndarray],
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    t0 = time.perf_counter()
    kw = _fit_kwargs(P, m_design, n_design, state_design, response_index)
    fit = fit_scrm_r_ar(**kw, est_cov=False, verbose=False)
    g, t, params, flip_g, flip_t = align_scrm_r_estimate(
        fit["theta_s"],
        fit["theta_h"],
        true_gamma,
        true_theta,
        fit["params"],
        fit["specs"],
    )
    met = loading_metrics_ar(true_params, params, fit["specs"])
    mf = fit["modelfit"]
    tech = fit.get("technical", {})
    row = {
        "fit_setting": "M0",
        "est_cov": 0,
        "rho_hat": float(fit.get("cov_est", 0.0)),
        "r_g": corr(g, true_gamma),
        "r_t": corr(t, true_theta),
        "r_g0": corr(g, t),
        "flip_g": int(flip_g),
        "flip_t": int(flip_t),
        "LogLik": float(mf["LogLik"]),
        "neg2LL": float(mf["-2LL"]),
        "AIC": float(mf["AIC"]),
        "BIC": float(mf["BIC"]),
        "CAIC": float(mf["CAIC"]),
        "param_count": int(mf["param_count"]),
        "m0_converged": int(is_fit_converged(fit)),
        "fit_valid": int(is_fit_converged(fit)),
        "sec": time.perf_counter() - t0,
        **convergence_from_fit(fit),
        **met,
    }
    fit_light = {
        "gamma": g,
        "theta": t,
        "params": params,
        "specs": fit["specs"],
        "modelfit": mf,
        "cov_est": float(fit.get("cov_est", 0.0)),
        "technical": tech,
        "_raw_fit": fit,
    }
    return fit_light, row


def _row_from_fit(
    fit: Dict[str, Any],
    *,
    true_gamma: np.ndarray,
    true_theta: np.ndarray,
    true_params: Sequence[np.ndarray],
    fit_setting: str,
    est_cov: bool,
    sec: float,
    extra: Dict[str, Any] | None = None,
) -> Dict[str, float]:
    raw = fit.get("_raw_fit", fit)
    g, t, params, flip_g, flip_t = align_scrm_r_estimate(
        raw["theta_s"],
        raw["theta_h"],
        true_gamma,
        true_theta,
        raw["params"],
        raw["specs"],
    )
    met = loading_metrics_ar(true_params, params, raw["specs"])
    mf = raw["modelfit"]
    tech = raw.get("technical", {})
    comparison_ll = float((extra or {}).get("m1_comparison_LogLik", mf["LogLik"]))
    param_count = int(mf["param_count"])
    P = len(true_gamma)
    neg2ll = -2.0 * comparison_ll
    row: Dict[str, Any] = {
        "fit_setting": fit_setting,
        "est_cov": int(bool(est_cov)),
        "rho_hat": float(raw.get("cov_est", 0.0)),
        "r_g": corr(g, true_gamma),
        "r_t": corr(t, true_theta),
        "r_g0": corr(g, t),
        "flip_g": int(flip_g),
        "flip_t": int(flip_t),
        "LogLik": comparison_ll,
        "neg2LL": neg2ll,
        "AIC": neg2ll + 2 * param_count,
        "BIC": neg2ll + np.log(P) * param_count,
        "CAIC": neg2ll + (np.log(P) + 1) * param_count,
        "param_count": param_count,
        "sec": sec,
        **convergence_from_fit(raw),
        **met,
    }
    if extra:
        row.update(extra)
    return row


def _fit_m1_direct(
    P: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence,
    response_index: np.ndarray,
    true_gamma: np.ndarray,
    true_theta: np.ndarray,
    true_params: Sequence[np.ndarray],
    fit_m0: Dict[str, Any],
    row_m0: Dict[str, float],
    *,
    max_attempts: int = 1,
    m1_seed: int = 0,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    t0 = time.perf_counter()
    ll0 = float(row_m0["LogLik"])
    raw_m0 = fit_m0["_raw_fit"]
    kw = _fit_kwargs(P, m_design, n_design, state_design, response_index)

    def _fit_fn(**kwargs):
        return fit_scrm_r_ar(**kw, **kwargs)

    fit_out, summary = fit_m1_from_m0(
        _fit_fn,
        raw_m0,
        ll0,
        {},
        max_attempts=max_attempts,
        m1_seed=m1_seed,
        use_m0_params=False,
    )
    extra = {
        **summary,
        "fit_valid": int(summary["m1_fit_valid"]),
    }
    if not summary["m1_fit_valid"]:
        extra["converged"] = 0
        extra["stop_reason"] = summary.get("stop_reason", "m1_nested_fit_failed")

    row = _row_from_fit(
        {"_raw_fit": fit_out},
        true_gamma=true_gamma,
        true_theta=true_theta,
        true_params=true_params,
        fit_setting="M1",
        est_cov=True,
        sec=time.perf_counter() - t0,
        extra=extra,
    )
    g, t, params, _, _ = align_scrm_r_estimate(
        fit_out["theta_s"],
        fit_out["theta_h"],
        true_gamma,
        true_theta,
        fit_out["params"],
        fit_out["specs"],
    )
    fit_light = {
        "gamma": g,
        "theta": t,
        "params": params,
        "specs": fit_out["specs"],
        "modelfit": fit_out["modelfit"],
        "cov_est": float(fit_out.get("cov_est", 0.0)),
        "technical": fit_out.get("technical", {}),
        "_raw_fit": fit_out,
    }
    return fit_light, row


def _invalid_nested_lrt(row_m1: Dict[str, float]) -> Dict[str, float]:
    nan = float("nan")
    return {
        "nested_lrt_valid": 0,
        "m1_fit_valid": int(row_m1.get("m1_fit_valid", 0)),
        "m1_attempts": int(row_m1.get("m1_attempts", 0)),
        "delta_ll": nan,
        "delta_neg2ll": nan,
        "lrt_df": 0,
        "chi2_p": nan,
        "reject_05": 0,
        "delta_bic": nan,
        "delta_aic": nan,
        "prefer_M1_bic": 0,
        "prefer_M1_aic": 0,
        "correct_select_lrt": nan,
        "correct_select_bic": nan,
    }


def nested_lrt(row_m0: Dict[str, float], row_m1: Dict[str, float], rho_true: float) -> Dict[str, float]:
    """Paired nested test M0 ⊂ M1; invalid if M1 did not beat converged M0."""
    m0_ok = int(row_m0.get("m0_converged", row_m0.get("converged", 0)))
    if not m0_ok or not int(row_m1.get("m1_fit_valid", 0)):
        return _invalid_nested_lrt(row_m1)

    ll0, ll1 = float(row_m0["LogLik"]), float(row_m1["LogLik"])
    tolerance = nested_ll_tolerance(ll0)
    if ll1 < ll0 - tolerance:
        return _invalid_nested_lrt(row_m1)

    comparison_ll1 = max(ll1, ll0)
    ll_clamped = int(ll1 < ll0)
    delta_ll = 2.0 * (comparison_ll1 - ll0)
    delta_neg2ll = float(delta_ll)
    df = int(row_m1["param_count"]) - int(row_m0["param_count"])
    if df <= 0:
        return _invalid_nested_lrt(row_m1)

    p_val = float(chi2.sf(max(delta_ll, 0.0), df))
    reject = int(p_val < 0.05)
    neg2ll1 = -2.0 * comparison_ll1
    q1 = int(row_m1["param_count"])
    log_p = (float(row_m0["BIC"]) - float(row_m0["neg2LL"])) / int(row_m0["param_count"])
    aic1 = neg2ll1 + 2 * q1
    bic1 = neg2ll1 + log_p * q1
    delta_bic = float(row_m0["BIC"]) - bic1
    delta_aic = float(row_m0["AIC"]) - aic1
    prefer_m1_bic = int(delta_bic > 0)
    prefer_m1_aic = int(delta_aic > 0)
    rt = float(rho_true)
    correct_lrt = int((rt == 0.0 and not reject) or (rt > 0.0 and bool(reject)))
    correct_bic = int((rt == 0.0 and not prefer_m1_bic) or (rt > 0.0 and bool(prefer_m1_bic)))
    return {
        "nested_lrt_valid": 1,
        "m1_fit_valid": int(row_m1.get("m1_fit_valid", 1)),
        "m1_attempts": int(row_m1.get("m1_attempts", 1)),
        "m1_nested_ll_tolerance": float(tolerance),
        "m1_raw_ll_gap": float(ll1 - ll0),
        "m1_ll_clamped": ll_clamped,
        "delta_ll": float(delta_ll),
        "delta_neg2ll": float(delta_neg2ll),
        "lrt_df": int(df),
        "chi2_p": p_val,
        "reject_05": reject,
        "delta_bic": delta_bic,
        "delta_aic": delta_aic,
        "prefer_M1_bic": prefer_m1_bic,
        "prefer_M1_aic": prefer_m1_aic,
        "correct_select_lrt": correct_lrt,
        "correct_select_bic": correct_bic,
    }


def fit_s6_pair(
    P: int,
    N: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence,
    response_index: np.ndarray,
    true_gamma: np.ndarray,
    true_theta: np.ndarray,
    true_params: Sequence[np.ndarray],
    rho_true: float,
    *,
    m1_max_attempts: int = 1,
    m1_seed: int = 0,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, float], Dict[str, float]]:
    """Return (fit_m0, fit_m1, row_m0, row_m1); caller merges nested_lrt."""
    sp = rare_item_fraction(response_index, state_design)
    fit_m0, row_m0 = _fit_m0(
        P,
        m_design,
        n_design,
        state_design,
        response_index,
        true_gamma,
        true_theta,
        true_params,
    )
    fit_m1, row_m1 = _fit_m1_direct(
        P,
        m_design,
        n_design,
        state_design,
        response_index,
        true_gamma,
        true_theta,
        true_params,
        fit_m0,
        row_m0,
        max_attempts=m1_max_attempts,
        m1_seed=m1_seed,
    )
    for row in (row_m0, row_m1):
        row["empty_rate"] = sp["empty_rate"]
        row["layer"] = sp["layer"]
        row["q_item"] = sp["q_item"]
        row["rho_true"] = float(rho_true)
        row["rho_bias"] = float(row["rho_hat"]) - float(rho_true) if row["fit_setting"] == "M1" else float("nan")
    return fit_m0, fit_m1, row_m0, row_m1


def save_fit_dir(fit_dir, fit_light: Dict[str, Any], row: Dict[str, float]) -> None:
    from pathlib import Path

    from sim.common.io import save_arrays, save_json, write_meta

    fit_dir = Path(fit_dir)
    fit_dir.mkdir(parents=True, exist_ok=True)
    save_arrays(fit_dir, gamma_hat=fit_light["gamma"], theta_hat=fit_light["theta"])
    for i, p in enumerate(fit_light["params"]):
        save_arrays(fit_dir, **{f"param_hat_{i}": p})
    write_meta(fit_dir, {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in row.items()})
    save_json(fit_dir, "technical.json", fit_light.get("technical", {}))
