"""Persist empirical calibration templates for S3 workers."""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict

from estimators.scrm_h.fit_ar import fit_scrm_h as fit_scrm_h_ar
from estimators.scrm_r.fit_ar import fit_scrm_r_ar
from estimators.scrm_r.data import load_empirical, slice_unit
from final_protocol import PROTOCOL_ID
from paths import ensure_repo_on_path
from protocol.fit_suite import fit_nrm, fit_scrm_h_protocol, fit_scrm_r_protocol
from sim.common.fit_convergence import convergence_from_fit, is_fit_converged

ensure_repo_on_path()

# Pickles from the L2r/L2 era reference renamed packages.
_LEGACY_MODULE_PREFIX = (
    ("estimators.l2r", "estimators.scrm_r"),
    ("estimators.l2", "estimators.scrm_h"),
)


class _TemplateUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):  # noqa: ANN001
        for old, new in _LEGACY_MODULE_PREFIX:
            if module == old or module.startswith(old + "."):
                module = new + module[len(old) :]
                break
        return super().find_class(module, name)


def _load_pickle(path: Path) -> Dict[str, Any]:
    with open(path, "rb") as f:
        return _TemplateUnpickler(f).load()


def build_and_save(unit: str, out_dir: Path, *, P: int) -> Dict[str, Any]:
    P0, _, m_all, n_all, sd_all, ri_all = load_empirical()
    Pu, Nu, m_u, n_u, sd_u, ri_u = slice_unit(P0, m_all, n_all, sd_all, ri_all, unit)
    scrm_r_rho0 = fit_scrm_r_protocol(Pu, Nu, m_u, n_u, sd_u, ri_u, verbose=False)
    scrm_h_rho0 = fit_scrm_h_protocol(Pu, Nu, m_u, n_u, sd_u, ri_u, verbose=False)

    fit_kwargs = {
        "P": Pu,
        "N": Nu,
        "m_design": m_u,
        "n_design": n_u,
        "state_design": sd_u,
        "response_index": ri_u,
        "K_coarse": 11,
        "K_fine": 31,
        "coarse_to_fine": True,
        "max_iter_coarse": 30,
        "max_iter_fine": 500,
        "max_iter_single": 500,
        "protect_coarse": 30,
        "stable_iter": 1,
        "stable_min_hits": 1,
        "require_both_criteria": False,
        "parameter_change_only": True,
    }

    def fit_free(fit_fn):
        fit = fit_fn(
            **fit_kwargs,
            params_init=None,
            cov_init=0.0,
            est_cov=True,
            verbose=False,
        )
        if not is_fit_converged(fit):
            raise RuntimeError(
                f"{unit}: empirical free-rho calibration failed: "
                f"{fit['modelfit'].get('stop_reason', '')}"
            )
        return fit, convergence_from_fit(fit)

    scrm_r_free, scrm_r_free_summary = fit_free(fit_scrm_r_ar)
    scrm_h_free, scrm_h_free_summary = fit_free(fit_scrm_h_ar)
    nrm_work = out_dir / f"nrm_calib_{unit}"
    nrm_fit = fit_nrm(ri_u, work_dir=nrm_work)
    nrm_item_coef = nrm_fit.get("item_coef")
    if not nrm_item_coef:
        raise RuntimeError(f"NRM empirical fit for {unit} did not export item_coef")
    tpl = {
        "estimation_protocol": PROTOCOL_ID,
        "unit": unit,
        "P": P,
        "Nu": Nu,
        "m_u": m_u,
        "n_u": n_u,
        "sd_u": sd_u,
        "scrm_r_rho0_specs": scrm_r_rho0["specs"],
        "scrm_r_rho0_params": scrm_r_rho0["params"],
        "scrm_r_frho_specs": scrm_r_free["specs"],
        "scrm_r_frho_params": scrm_r_free["params"],
        "scrm_h_rho0_specs": scrm_h_rho0["specs"],
        "scrm_h_rho0_params": scrm_h_rho0["params"],
        "scrm_h_frho_specs": scrm_h_free["specs"],
        "scrm_h_frho_params": scrm_h_free["params"],
        "rho_emp_r": float(scrm_r_free.get("cov_est", 0.0)),
        "rho_emp_h": float(scrm_h_free.get("cov_est", 0.0)),
        "scrm_r_frho_summary": scrm_r_free_summary,
        "scrm_h_frho_summary": scrm_h_free_summary,
        "nrm_item_coef": nrm_item_coef,
        # legacy aliases
        "scrm_r_specs": scrm_r_rho0["specs"],
        "scrm_r_params": scrm_r_rho0["params"],
        "scrm_h_specs": scrm_h_rho0["specs"],
        "scrm_h_params": scrm_h_rho0["params"],
        "l2_specs": scrm_h_rho0["specs"],
        "l2_params": scrm_h_rho0["params"],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"template_{unit}.pkl", "wb") as f:
        pickle.dump(tpl, f, protocol=pickle.HIGHEST_PROTOCOL)
    meta = {
        "estimation_protocol": PROTOCOL_ID,
        "unit": unit,
        "P": P,
        "Nu": Nu,
        "dgp_models": [
            "SCRM-r_rho0",
            "SCRM-r_free",
            "SCRM-h_rho0",
            "SCRM-h_free",
            "NRM",
        ],
        "rho_emp_r": tpl["rho_emp_r"],
        "rho_emp_h": tpl["rho_emp_h"],
        "free_rho_convergence": {
            "SCRM-r": scrm_r_free_summary,
            "SCRM-h": scrm_h_free_summary,
        },
        "item_param_source": {
            "SCRM-r_rho0": "empirical SCRM-r est_cov=False",
            "SCRM-r_free": "empirical SCRM-r est_cov=True",
            "SCRM-h_rho0": "empirical SCRM-h est_cov=False",
            "SCRM-h_free": "empirical SCRM-h est_cov=True",
            "NRM": "empirical NRM (mirt nominal on unit data)",
        },
    }
    (out_dir / f"template_{unit}.json").write_text(
        json.dumps(meta, indent=2),
        encoding="utf-8",
    )
    return tpl


def _normalize_template_keys(tpl: Dict[str, Any]) -> Dict[str, Any]:
    if "scrm_r_rho0_specs" not in tpl:
        tpl["scrm_r_rho0_specs"] = tpl.get("scrm_r_specs")
        tpl["scrm_r_rho0_params"] = tpl.get("scrm_r_params")
    if "scrm_h_rho0_specs" not in tpl:
        tpl["scrm_h_rho0_specs"] = tpl.get("scrm_h_specs") or tpl.get("l2_specs")
        tpl["scrm_h_rho0_params"] = tpl.get("scrm_h_params") or tpl.get("l2_params")
    if "scrm_r_frho_specs" not in tpl:
        raise KeyError("template missing SCRM-r free-ρ fields; run with --rebuild-templates")
    if "scrm_h_frho_specs" not in tpl:
        raise KeyError("template missing SCRM-h free-ρ fields; run with --rebuild-templates")
    if "nrm_item_coef" not in tpl:
        raise KeyError("template missing NRM item_coef; run with --rebuild-templates")
    return tpl


def load_template(unit: str, template_dir: Path) -> Dict[str, Any]:
    path = template_dir / f"template_{unit}.pkl"
    try:
        tpl = _load_pickle(path)
    except (ModuleNotFoundError, AttributeError, pickle.UnpicklingError) as exc:
        raise KeyError(
            f"template_{unit}.pkl is stale or incompatible ({exc}); run with --rebuild-templates"
        ) from exc
    return _normalize_template_keys(tpl)


def template_is_usable(unit: str, template_dir: Path) -> bool:
    """Return True if cached template can be loaded without rebuild."""
    path = template_dir / f"template_{unit}.pkl"
    if not path.exists():
        return False
    try:
        tpl = load_template(unit, template_dir)
    except KeyError:
        return False
    return tpl.get("estimation_protocol") == PROTOCOL_ID
