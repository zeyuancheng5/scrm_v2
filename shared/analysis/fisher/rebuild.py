"""Rebuild SCRM-r / SCRM-h fit dicts from saved β arrays (no EM refit)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from sim.channel_plus.fit_bundle import list_param_arrays


def has_param_bundle(rep_dir: Path, prefix: str = "") -> bool:
    rep_dir = Path(rep_dir)
    param_prefix = f"param_hat{('_' + prefix) if prefix else ''}"
    return (rep_dir / f"{param_prefix}_0.npy").is_file()


def has_person_bundle(rep_dir: Path, prefix: str = "") -> bool:
    rep_dir = Path(rep_dir)
    tag = f"_{prefix}" if prefix else ""
    return (rep_dir / f"gamma_hat{tag}.npy").is_file() and (rep_dir / f"theta_hat{tag}.npy").is_file()


def _load_person_scores(rep_dir: Path, prefix: str) -> Tuple[np.ndarray, np.ndarray]:
    tag = f"_{prefix}" if prefix else ""
    gamma = np.load(rep_dir / f"gamma_hat{tag}.npy")
    theta = np.load(rep_dir / f"theta_hat{tag}.npy")
    return gamma, theta


def rebuild_scrm_r_fit(
    rep_dir: Path,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence,
    *,
    prefix: str = "",
) -> Dict[str, Any]:
    from estimators.scrm_r.models_ar import make_scrm_r_specs

    rep_dir = Path(rep_dir)
    param_prefix = f"param_hat{('_' + prefix) if prefix else ''}"
    params = list_param_arrays(rep_dir, param_prefix)
    specs = make_scrm_r_specs(list(m_design), list(n_design), list(state_design))
    if len(params) != len(specs):
        raise ValueError(f"SCRM-r params {len(params)} != specs {len(specs)} in {rep_dir}")
    gamma, theta = _load_person_scores(rep_dir, prefix)
    return {"specs": specs, "params": params, "gamma": gamma, "theta": theta}


def rebuild_scrm_h_fit(
    rep_dir: Path,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence,
    *,
    prefix: str = "SCRM-h",
) -> Dict[str, Any]:
    from estimators.scrm_h.models_ar import make_scrm_h_specs

    rep_dir = Path(rep_dir)
    param_prefix = f"param_hat{('_' + prefix) if prefix else ''}"
    params = list_param_arrays(rep_dir, param_prefix)
    specs = make_scrm_h_specs(list(m_design), list(n_design), list(state_design))
    if len(params) != len(specs):
        raise ValueError(f"SCRM-h params {len(params)} != specs {len(specs)} in {rep_dir}")
    gamma, theta = _load_person_scores(rep_dir, prefix)
    return {"specs": specs, "params": params, "gamma": gamma, "theta": theta}


def attach_specs(fit: Dict[str, Any], model: str, m_design, n_design, state_design) -> Dict[str, Any]:
    """Attach specs to a bundle loaded via ``load_fit_bundle``."""
    if model == "SCRM-r":
        from estimators.scrm_r.models_ar import make_scrm_r_specs

        fit["specs"] = make_scrm_r_specs(list(m_design), list(n_design), list(state_design))
    elif model == "SCRM-h":
        from estimators.scrm_h.models_ar import make_scrm_h_specs

        fit["specs"] = make_scrm_h_specs(list(m_design), list(n_design), list(state_design))
    else:
        raise ValueError(f"unsupported model for Fisher rebuild: {model!r}")
    if len(fit["params"]) != len(fit["specs"]):
        raise ValueError(f"{model}: params/specs length mismatch")
    return fit
