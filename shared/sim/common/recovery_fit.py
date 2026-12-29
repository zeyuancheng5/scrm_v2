"""SCRM-r / SCRM-h recovery fit + metrics (shared by S1/S2)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import numpy as np

from protocol.fit_suite import fit_scrm_h_protocol, fit_scrm_r_protocol
from protocol.metrics import corr
from sim.common.fit_convergence import convergence_from_fit
from sim.dgp.dgp_scrm_h import align_scrm_h_estimate, loading_metrics_ar as loading_metrics_scrm_h
from sim.dgp.dgp_scrm_r_ar import align_scrm_r_estimate, loading_metrics_ar as loading_metrics_scrm_r
from sim.sparse import rare_item_fraction

# Scalars written to rep meta.json and fit/meta.json
FIT_RECORD_SCALAR_FIELDS: tuple[str, ...] = (
    "fit_model",
    "converged",
    "stop_reason",
    "n_iter",
    "n_iter_coarse",
    "n_iter_fine",
    "LogLik",
    "neg2LL",
    "AIC",
    "BIC",
    "CAIC",
    "param_count",
    "last_nll_rate",
    "last_param_change",
    "rho_hat",
    "est_cov",
    "r_g0",
    "fit_valid",
    "sec",
)


def _nan_if_missing(val: Any, default: float = float("nan")) -> float:
    try:
        if val is None:
            return default
        v = float(val)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def recovery_fit_fields(fit: Dict[str, Any], gamma_hat: np.ndarray, theta_hat: np.ndarray) -> Dict[str, Any]:
    """Convergence + IC + correlation from a protocol fit dict."""
    raw = fit.get("raw", fit)
    mf = dict(fit.get("modelfit", raw.get("modelfit", {})))
    tech = dict(fit.get("technical", raw.get("technical", {})))
    conv = convergence_from_fit(raw if "modelfit" in raw else {"modelfit": mf, "technical": tech})

    n_iter = int(mf.get("n_iter", conv.get("n_iter", 0)))
    n_iter_coarse = int(tech.get("itertime_coarse", tech.get("n_iter_coarse", 0)))
    n_iter_fine = int(tech.get("itertime_fine", tech.get("n_iter_fine", 0)))
    if n_iter_coarse == 0 and n_iter_fine == 0 and n_iter > 0:
        # single-stage: all iterations counted on fine/em field
        n_iter_fine = n_iter

    row: Dict[str, Any] = {
        "fit_model": str(fit.get("label", raw.get("model", ""))),
        "converged": int(conv["converged"]),
        "stop_reason": str(conv["stop_reason"]),
        "n_iter": n_iter,
        "n_iter_coarse": n_iter_coarse,
        "n_iter_fine": n_iter_fine,
        "LogLik": float(mf["LogLik"]),
        "neg2LL": float(mf["-2LL"]),
        "AIC": float(mf["AIC"]),
        "BIC": float(mf["BIC"]),
        "CAIC": float(mf.get("CAIC", float("nan"))),
        "param_count": int(mf["param_count"]),
        "last_nll_rate": _nan_if_missing(mf.get("last_nll_rate")),
        "last_param_change": _nan_if_missing(mf.get("last_param_change")),
        "rho_hat": float(raw.get("cov_est", fit.get("cov_est", 0.0))),
        "est_cov": int(bool(tech.get("est_cov", False))),
        "r_g0": float(corr(gamma_hat, theta_hat)),
        "fit_valid": int(conv["converged"]),
    }
    if "ll_coarse" in tech:
        row["LogLik_coarse"] = _nan_if_missing(tech.get("ll_coarse"))
    return row


def save_recovery_fit_artifacts(
    rep_dir: Path,
    fit_light: Dict[str, Any],
    row: Dict[str, Any],
    *,
    n_items: int | None = None,
) -> None:
    """Persist fit scalars under fit/meta.json and list saved arrays."""
    from sim.common.io import save_json, write_meta

    rep_dir = Path(rep_dir)
    fit_dir = rep_dir / "fit"
    fit_dir.mkdir(parents=True, exist_ok=True)

    artifacts = ["gamma_hat.npy", "theta_hat.npy"]
    if n_items is None:
        n_items = len(fit_light.get("params", []))
    for i in range(n_items):
        artifacts.append(f"param_hat_{i}.npy")

    fit_meta = {k: row[k] for k in FIT_RECORD_SCALAR_FIELDS if k in row}
    fit_meta["artifacts"] = artifacts
    if "modelfit" in fit_light:
        fit_meta["modelfit"] = {
            k: (float(v) if isinstance(v, (float, np.floating)) else v)
            for k, v in fit_light["modelfit"].items()
        }
    write_meta(fit_dir, fit_meta)
    technical = fit_light.get("technical", {})
    if technical:
        save_json(fit_dir, "technical.json", technical)


def fit_scrm_rar_recovery(
    P: int,
    N: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence,
    response_index: np.ndarray,
    true_gamma: np.ndarray,
    true_theta: np.ndarray,
    true_params: Sequence[np.ndarray],
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """Fit SCRM-r and return (fit_dict_light, metrics_row)."""
    t0 = time.perf_counter()
    fit = fit_scrm_r_protocol(
        P, N, m_design, n_design, state_design, response_index, verbose=False
    )
    g, t, params, flip_g, flip_t = align_scrm_r_estimate(
        fit["gamma"],
        fit["theta"],
        true_gamma,
        true_theta,
        fit["params"],
        fit["specs"],
    )
    met = loading_metrics_scrm_r(true_params, params, fit["specs"])
    sp = rare_item_fraction(response_index, state_design)
    row = {
        "r_g": corr(g, true_gamma),
        "r_t": corr(t, true_theta),
        "flip_g": int(flip_g),
        "flip_t": int(flip_t),
        "empty_rate": sp["empty_rate"],
        "layer": sp["layer"],
        "q_item": sp["q_item"],
        "sec": time.perf_counter() - t0,
        **recovery_fit_fields(fit, g, t),
        **met,
    }
    fit_light = {
        "gamma": g,
        "theta": t,
        "params": params,
        "specs": fit["specs"],
        "modelfit": fit["modelfit"],
        "technical": fit.get("technical", {}),
        "raw": fit.get("raw"),
    }
    return fit_light, row


# Back-compat alias
fit_scrm_r_recovery = fit_scrm_rar_recovery


def fit_scrm_h_recovery(
    P: int,
    N: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence,
    response_index: np.ndarray,
    true_gamma: np.ndarray,
    true_theta: np.ndarray,
    true_params: Sequence[np.ndarray],
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    t0 = time.perf_counter()
    fit = fit_scrm_h_protocol(
        P, N, m_design, n_design, state_design, response_index, verbose=False
    )
    g, t, params, flip_g, flip_t = align_scrm_h_estimate(
        fit["gamma"],
        fit["theta"],
        true_gamma,
        true_theta,
        fit["params"],
        fit["specs"],
    )
    met = loading_metrics_scrm_h(true_params, params, fit["specs"])
    sp = rare_item_fraction(response_index, state_design)
    row = {
        "r_g": corr(g, true_gamma),
        "r_t": corr(t, true_theta),
        "flip_g": int(flip_g),
        "flip_t": int(flip_t),
        "empty_rate": sp["empty_rate"],
        "layer": sp["layer"],
        "q_item": sp["q_item"],
        "sec": time.perf_counter() - t0,
        **recovery_fit_fields(fit, g, t),
        **met,
    }
    fit_light = {
        "gamma": g,
        "theta": t,
        "params": params,
        "specs": fit["specs"],
        "modelfit": fit["modelfit"],
        "technical": fit.get("technical", {}),
        "raw": fit.get("raw"),
    }
    return fit_light, row
