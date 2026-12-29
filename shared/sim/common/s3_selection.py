"""Study 3 truth labels, 5-model IC pool, and correctness helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from final_protocol import PROTOCOL_ID
from sim.common.io import is_rep_done, read_meta, save_arrays, save_json
from sim.common.fit_convergence import convergence_from_fit, flatten_model_convergence, rep_complete
from sim.metrics import ic_from_ll

S3_IC_POOL = 5

# Persisted per-model fit scalars in meta.json / selection.csv
S3_IC_EXPORT_FIELDS: tuple[str, ...] = (
    "LogLik",
    "neg2LL",
    "AIC",
    "BIC",
    "CAIC",
    "param_count",
)

S3_FIT_MODELS: tuple[str, ...] = (
    "SCRM-r_rho0",
    "SCRM-r_free",
    "SCRM-h_rho0",
    "SCRM-h_free",
    "NRM",
)

S3_LEGACY_BASE_MODELS: tuple[str, ...] = ("SCRM-r_rho0", "SCRM-h_rho0", "NRM")
S3_INCREMENTAL_MODELS: tuple[str, ...] = ("SCRM-r_free", "SCRM-h_free")

SCRM_R_MODELS = ("SCRM-r_rho0", "SCRM-r_free")
SCRM_H_MODELS = ("SCRM-h_rho0", "SCRM-h_free")

# Truth DGP labels match the fit-model labels one-to-one.
S3_TRUTHS: tuple[str, ...] = S3_FIT_MODELS

LEGACY_TRUTH_MAP: dict[str, str] = {
    "SCRM-r": "SCRM-r_rho0",
    "SCRM-h": "SCRM-h_rho0",
    "SCRM-h_frho": "SCRM-h_free",
    "NRM": "NRM",
}

LEGACY_MODEL_MAP: dict[str, str] = {
    "SCRM-r": "SCRM-r_rho0",
    "SCRM-h": "SCRM-h_rho0",
    "NRM": "NRM",
}

TRUTH_CODES: dict[str, int] = {t: i + 1 for i, t in enumerate(S3_TRUTHS)}


def truth_family(truth: str) -> str:
    truth = LEGACY_TRUTH_MAP.get(truth, truth)
    if truth == "NRM":
        return "NRM"
    if truth.startswith("SCRM-r"):
        return "SCRM-r"
    if truth.startswith("SCRM-h"):
        return "SCRM-h"
    return truth


def truth_rho_setting(truth: str) -> Optional[str]:
    truth = LEGACY_TRUTH_MAP.get(truth, truth)
    if truth == "NRM":
        return None
    if truth.endswith("_rho0"):
        return "0"
    if truth.endswith("_free"):
        return "frho"
    return None


def normalize_truth(truth: str) -> str:
    return LEGACY_TRUTH_MAP.get(truth, truth)


def exact_winner_truth(truth: str) -> str:
    return normalize_truth(truth)


def family_from_winner(winner: str) -> str:
    if winner == "NRM":
        return "NRM"
    if winner.startswith("SCRM-r"):
        return "SCRM-r"
    if winner.startswith("SCRM-h"):
        return "SCRM-h"
    if winner in ("SCRM-r", "SCRM-h"):
        return winner
    return winner


def is_family_correct(winner: str, truth: str) -> bool:
    return family_from_winner(winner) == truth_family(truth)


def is_rho_structure_correct(winner: str, truth: str) -> bool:
    truth = normalize_truth(truth)
    if truth == "NRM":
        return winner == "NRM"
    return winner == truth


def _normalize_ic_row(row: dict) -> dict:
    model = LEGACY_MODEL_MAP.get(str(row["model"]), str(row["model"]))
    out = {"model": model}
    for k in (
        "LogLik",
        "neg2LL",
        "AIC",
        "BIC",
        "CAIC",
        "param_count",
        "converged",
        "stop_reason",
        "n_iter",
        "last_nll_rate",
        "last_param_change",
        "rho_hat",
        "fit_valid",
    ):
        if k in row and pd.notna(row[k]):
            out[k] = row[k]
    return out


def ic_fields_to_meta(ic_rows: dict[str, dict]) -> dict[str, float | int]:
    """Flatten ic rows to meta/selection columns: LogLik_SCRM-r_rho0, etc."""
    out: dict[str, float | int] = {}
    for model, rec in ic_rows.items():
        for key in S3_IC_EXPORT_FIELDS:
            if key not in rec:
                continue
            val = rec[key]
            if pd.isna(val):
                continue
            out[f"{key}_{model}"] = int(val) if key == "param_count" else float(val)
        for key in ("fit_valid",):
            if key in rec and pd.notna(rec[key]):
                out[f"{key}_{model}"] = int(rec[key])
    return out


def enrich_meta_from_ic(meta: dict, rep_dir: Path) -> dict:
    """Merge LogLik/param_count (and IC) from ic.csv into a meta dict."""
    ic_rows = load_ic_rows(rep_dir)
    if not ic_rows:
        return meta
    merged = dict(meta)
    merged.update(ic_fields_to_meta(ic_rows))
    merged.update(flatten_model_convergence(ic_rows))
    return merged


def load_ic_rows(rep_dir: Path) -> dict[str, dict]:
    """Load ic.csv rows keyed by canonical 5-model names."""
    ic_path = rep_dir / "ic.csv"
    if not ic_path.exists():
        return {}
    df = pd.read_csv(ic_path)
    out: dict[str, dict] = {}
    for _, row in df.iterrows():
        rec = _normalize_ic_row(row.to_dict())
        out[str(rec["model"])] = rec
    return out


def has_legacy_base_ic(rows: dict[str, dict]) -> bool:
    return all(m in rows for m in S3_LEGACY_BASE_MODELS)


def missing_fit_models(rep_dir: Path) -> list[str]:
    if not (rep_dir / "response_index.npy").exists():
        return list(S3_FIT_MODELS)
    rows = load_ic_rows(rep_dir)
    missing = [m for m in S3_FIT_MODELS if m not in rows]
    for pair in (SCRM_R_MODELS, SCRM_H_MODELS):
        if any(m not in rows or "converged" not in rows.get(m, {}) for m in pair):
            for m in pair:
                if m not in missing:
                    missing.append(m)
    return missing


def is_s3_rep_done(rep_dir: Path) -> bool:
    if not is_rep_done(rep_dir):
        return False
    if not (rep_dir / "response_index.npy").exists():
        return False
    if read_meta(rep_dir).get("estimation_protocol") != PROTOCOL_ID:
        return False
    return len(missing_fit_models(rep_dir)) == 0


def s3_job_mode(
    rep_dir: Path, *, resume: bool, refit_only: bool, force_regen: bool = False
) -> Optional[str]:
    """
    Return job mode or None (skip).

    - ``full``       : generate data + fit all 5 models
    - ``incremental``: reuse legacy 3-model IC; fit only SCRM-r_free / SCRM-h_free
    - ``fit_all``    : data exist, no reusable legacy IC → fit all 5 (no regen)
    """
    has_ri = (rep_dir / "response_index.npy").exists()
    protocol_current = (
        has_ri and read_meta(rep_dir).get("estimation_protocol") == PROTOCOL_ID
    )
    if has_ri and not protocol_current:
        return "fit_all" if refit_only else "full"
    if force_regen and has_ri and not refit_only:
        return "full"

    missing = missing_fit_models(rep_dir) if has_ri else list(S3_FIT_MODELS)

    if not missing:
        return None
    if resume and is_s3_rep_done(rep_dir):
        return None

    if not has_ri:
        return None if refit_only else "full"

    rows = load_ic_rows(rep_dir)
    if has_legacy_base_ic(rows) and set(missing) <= set(S3_INCREMENTAL_MODELS):
        return "incremental"

    if refit_only:
        return None

    if len(missing) == len(S3_FIT_MODELS):
        return "fit_all"
    return "fit_all"


def s3_rep_valid(meta: dict) -> bool:
    """Rep counts toward target R when all five candidate fits converged."""
    return rep_complete(meta) and int(meta.get("selection_valid", 0)) == 1


def selection_valid_from_rows(rows: Dict[str, dict]) -> int:
    return int(all(int(rows[m].get("fit_valid", 0)) for m in S3_FIT_MODELS))


def _ic_row(
    model: str,
    fit: dict,
    P: int,
    *,
    fit_valid: int = 1,
    extra: Optional[dict] = None,
) -> dict:
    mf = fit["modelfit"]
    ic = ic_from_ll(float(mf["LogLik"]), int(mf["param_count"]), P)
    row = {
        "model": model,
        **ic,
        "rho_hat": float(fit.get("cov_est", 0.0)),
        "fit_valid": int(fit_valid),
        **convergence_from_fit(fit),
    }
    if extra:
        row.update(extra)
    return row


def _fit_scrm_ic_models(
    channel: str,
    model_fixed: str,
    model_free: str,
    P: int,
    Nu: int,
    m_u,
    n_u,
    sd_u,
    response_index,
    *,
    verbose: bool = False,
    artifact_root: Optional[Path] = None,
) -> Tuple[dict, dict]:
    """Independently fit the fixed- and free-correlation models."""
    if channel == "r":
        from estimators.scrm_r.fit_ar import fit_scrm_r_ar as fit_fn
    elif channel == "h":
        from estimators.scrm_h.fit_ar import fit_scrm_h as fit_fn
    else:
        raise ValueError(f"unknown channel {channel!r}")

    kw = {
        "P": P,
        "N": Nu,
        "m_design": m_u,
        "n_design": n_u,
        "state_design": sd_u,
        "response_index": response_index,
        "K_coarse": 11,
        "K_fine": 31,
        "coarse_to_fine": True,
        "max_iter_coarse": 30,
        "max_iter_fine": 500,
        "max_iter_single": 500,
        "protect_coarse": 30,
        "stable_iter": 1,
        "require_both_criteria": False,
        "stable_min_hits": 1,
        "parameter_change_only": True,
    }
    fit_fixed = fit_fn(**kw, est_cov=False, verbose=verbose)
    fit_free = fit_fn(
        **kw,
        params_init=None,
        cov_init=0.0,
        est_cov=True,
        verbose=verbose,
    )
    fixed_converged = int(bool(fit_fixed["modelfit"].get("converged", False)))
    free_converged = int(bool(fit_free["modelfit"].get("converged", False)))
    row_fixed = _ic_row(model_fixed, fit_fixed, P, fit_valid=fixed_converged)
    row_free = _ic_row(model_free, fit_free, P, fit_valid=free_converged)
    if artifact_root is not None:
        _save_s3_scrm_fit(artifact_root, model_fixed, fit_fixed, row_fixed)
        _save_s3_scrm_fit(artifact_root, model_free, fit_free, row_free)
    return row_fixed, row_free


def _save_s3_scrm_fit(root: Path, model: str, fit: dict, row: dict) -> None:
    target = Path(root) / model
    target.mkdir(parents=True, exist_ok=True)
    save_arrays(
        target,
        gamma_hat=np.asarray(fit["theta_s"], dtype=np.float64),
        theta_hat=np.asarray(fit["theta_h"], dtype=np.float64),
    )
    for item, param in enumerate(fit["params"]):
        save_arrays(target, **{f"param_hat_{item}": np.asarray(param, dtype=np.float64)})
    save_json(target, "fit.json", row)
    save_json(target, "technical.json", fit.get("technical", {}))


def _save_s3_nrm_fit(root: Path, fit: dict, row: dict) -> None:
    target = Path(root) / "NRM"
    target.mkdir(parents=True, exist_ok=True)
    if "eap" in fit:
        save_arrays(target, theta_hat=np.asarray(fit["eap"], dtype=np.float64))
    if "item_coef" in fit:
        save_arrays(target, item_coef=np.asarray(fit["item_coef"], dtype=np.float64))
    save_json(target, "fit.json", row)


def _pair_needs_refit(
    pair: Tuple[str, str],
    to_fit: set[str],
    reuse: dict[str, dict],
) -> bool:
    fixed_model, free_model = pair
    if fixed_model in to_fit or free_model in to_fit:
        return True
    if fixed_model not in reuse or free_model not in reuse:
        return True
    if not int(reuse[fixed_model].get("fit_valid", 0)) or not int(
        reuse[free_model].get("fit_valid", 0)
    ):
        return True
    return False


def _fit_single_model(
    model: str,
    P: int,
    Nu: int,
    m_u,
    n_u,
    sd_u,
    response_index,
    work_dir: Path,
    *,
    verbose: bool = False,
    use_mirt_daemon: bool = True,
    artifact_root: Optional[Path] = None,
) -> dict:
    if model == "NRM":
        fit = _fit_nrm_ic(response_index, work_dir, use_daemon=use_mirt_daemon)
        row = _ic_row(model, fit, P, fit_valid=int(fit["modelfit"].get("converged", True)))
        if artifact_root is not None:
            _save_s3_nrm_fit(artifact_root, fit, row)
        return row
    raise ValueError(f"unknown model {model!r}; use _fit_scrm_ic_models for SCRM models")


def run_s3_fit_pool(
    P: int,
    Nu: int,
    m_u,
    n_u,
    sd_u,
    response_index,
    work_dir: Path,
    *,
    verbose: bool = False,
    use_mirt_daemon: bool = True,
    only_models: Optional[Sequence[str]] = None,
    reuse_rows: Optional[dict[str, dict]] = None,
    artifact_root: Optional[Path] = None,
) -> List[dict]:
    reuse = dict(reuse_rows or {})
    if only_models is None:
        to_fit = {m for m in S3_FIT_MODELS if m not in reuse}
    else:
        to_fit = {m for m in only_models if m not in reuse}

    rows_by_model: dict[str, dict] = dict(reuse)

    if _pair_needs_refit(SCRM_R_MODELS, to_fit, reuse):
        row_fixed, row_free = _fit_scrm_ic_models(
            "r",
            *SCRM_R_MODELS,
            P,
            Nu,
            m_u,
            n_u,
            sd_u,
            response_index,
            verbose=verbose,
            artifact_root=artifact_root,
        )
        rows_by_model[SCRM_R_MODELS[0]] = row_fixed
        rows_by_model[SCRM_R_MODELS[1]] = row_free
    if _pair_needs_refit(SCRM_H_MODELS, to_fit, reuse):
        row_fixed, row_free = _fit_scrm_ic_models(
            "h",
            *SCRM_H_MODELS,
            P,
            Nu,
            m_u,
            n_u,
            sd_u,
            response_index,
            verbose=verbose,
            artifact_root=artifact_root,
        )
        rows_by_model[SCRM_H_MODELS[0]] = row_fixed
        rows_by_model[SCRM_H_MODELS[1]] = row_free
    if "NRM" in to_fit or "NRM" not in rows_by_model:
        rows_by_model["NRM"] = _fit_single_model(
            "NRM",
            P,
            Nu,
            m_u,
            n_u,
            sd_u,
            response_index,
            work_dir,
            verbose=verbose,
            use_mirt_daemon=use_mirt_daemon,
            artifact_root=artifact_root,
        )

    rows = [rows_by_model[m] for m in S3_FIT_MODELS]
    if len(rows) != len(S3_FIT_MODELS):
        have = {r["model"] for r in rows}
        absent = [m for m in S3_FIT_MODELS if m not in have]
        raise RuntimeError(f"incomplete IC pool: missing {absent}")
    return rows


def _fit_nrm_ic(
    response_index,
    work_dir: Path,
    *,
    use_daemon: bool = True,
) -> dict:
    ri = np.asarray(response_index, dtype=np.int64)
    if use_daemon:
        from protocol.mirt_daemon import get_mirt_daemon

        recs = get_mirt_daemon().fit_models(
            [{"name": "NRM", "itemtype": "nominal", "mat": ri.astype(np.int32, copy=False)}],
            timeout=300.0,
        )
        rec = recs[0]
        if not rec.get("ok"):
            raise RuntimeError(rec.get("error") or "NRM daemon fit failed")
        return {
            "modelfit": {
                "LogLik": float(rec["LogLik"]),
                "param_count": int(rec["param_count"]),
                "converged": bool(rec.get("converged", True)),
                "stop_reason": str(rec.get("stop_reason", "mirt_ok")),
            },
            "eap": np.asarray(rec.get("eap", []), dtype=np.float64),
            "item_coef": np.asarray(rec.get("item_coef", []), dtype=np.float64),
        }

    from protocol.fit_suite import fit_nrm

    work_dir.mkdir(parents=True, exist_ok=True)
    return fit_nrm(ri, work_dir=work_dir / "nrm", ic_only=True)


def winner_correctness(winners: Dict[str, str], truth: str) -> Dict[str, Any]:
    exact = exact_winner_truth(truth)
    out: Dict[str, Any] = {}
    for crit, winner in winners.items():
        out[f"correct_{crit}"] = int(winner == exact)
        out[f"correct_family_{crit}"] = int(is_family_correct(winner, truth))
        out[f"correct_rho_{crit}"] = int(is_rho_structure_correct(winner, truth))
    return out


def rep_work_summary(rep_dir: Path) -> dict[str, Any]:
    """Inventory helper: status + missing models + fit count."""
    has_ri = (rep_dir / "response_index.npy").exists()
    missing = missing_fit_models(rep_dir) if has_ri else list(S3_FIT_MODELS)
    rows = load_ic_rows(rep_dir) if has_ri else {}
    if not has_ri:
        status = "need_full"
        fits_needed = len(S3_FIT_MODELS)
    elif not missing:
        status = "complete"
        fits_needed = 0
    elif has_legacy_base_ic(rows) and set(missing) <= set(S3_INCREMENTAL_MODELS):
        status = "incremental"
        fits_needed = len(missing)
    else:
        status = "fit_all"
        fits_needed = len(missing)
    return {
        "status": status,
        "missing": missing,
        "fits_needed": fits_needed,
        "has_legacy_base": has_legacy_base_ic(rows),
    }
