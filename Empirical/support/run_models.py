from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from emp_config import (
    AGGREGATED_MODELS,
    CORE_MODELS,
    DATA_ROOT,
    DISPLAY_NAMES,
    K_COARSE,
    K_FINE,
    MAX_ITER_COARSE,
    MAX_ITER_FINE,
    MODELS,
    MRM_CHAINS,
    MRM_ITER,
    MRM_SEED,
    MRM_WARMUP,
    OUTPUT_ROOT,
    PARAMETER_TOLERANCE,
    ROOT,
    SOURCE_PROJECT,
    STAN_ROOT,
    UNITS,
)
from data_loader import load_unit, nonempty_patterns, validation_rows


def json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(json_value(value), indent=2, ensure_ascii=False), encoding="utf-8")


def common_fit_kwargs(est_cov: bool) -> dict[str, Any]:
    return {
        "K_coarse": K_COARSE,
        "K_fine": K_FINE,
        "coarse_to_fine": True,
        "max_iter_coarse": MAX_ITER_COARSE,
        "max_iter_fine": MAX_ITER_FINE,
        "protect_coarse": MAX_ITER_COARSE,
        "tol_change_coarse": PARAMETER_TOLERANCE,
        "tol_change_fine": PARAMETER_TOLERANCE,
        "accelerate": "none",
        "stable_iter": 1,
        "stable_min_hits": 1,
        "require_both_criteria": False,
        "parameter_change_only": True,
        "cov_init": 0.0,
        "est_cov": est_cov,
    }


def save_item_parameters(out_dir: Path, fit: dict[str, Any]) -> None:
    params = fit.get("params")
    specs = fit.get("specs")
    if params is None:
        item_coef = fit.get("item_coef")
        if item_coef is None:
            return
        rows = []
        for item, coef in enumerate(item_coef, start=1):
            for parameter in ("ak", "d"):
                for category, value in enumerate(np.asarray(coef[parameter]), start=0):
                    rows.append(
                        {
                            "item": item,
                            "parameter": parameter,
                            "level": category,
                            "value": float(value),
                        }
                    )
        pd.DataFrame(rows).to_csv(out_dir / "item_parameters.csv", index=False)
        return

    arrays = {f"item_{item:03d}": np.asarray(beta) for item, beta in enumerate(params, start=1)}
    np.savez_compressed(out_dir / "item_parameters.npz", **arrays)
    rows = []
    for item, beta in enumerate(params, start=1):
        names = list(getattr(specs[item - 1], "param_names", [])) if specs else []
        for index, value in enumerate(np.asarray(beta).ravel()):
            rows.append(
                {
                    "item": item,
                    "parameter_index": index,
                    "parameter": names[index] if index < len(names) else f"p{index}",
                    "value": float(value),
                }
            )
    pd.DataFrame(rows).to_csv(out_dir / "item_parameters.csv", index=False)


def save_aggregated_fit(
    unit: str,
    model: str,
    fit: dict[str, Any],
    out_dir: Path,
    runtime: float,
    protocol_extra: dict[str, Any] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    modelfit = dict(fit["modelfit"])
    modelfit.setdefault("-2LL", -2.0 * float(modelfit["LogLik"]))
    modelfit["runtime_sec_total"] = runtime
    summary = {
        "unit": unit,
        "model": model,
        "observation_space": "aggregated selected-count and correct-selected-count categories",
        "protocol": {
            "K_coarse": K_COARSE,
            "max_iter_coarse": MAX_ITER_COARSE,
            "K_fine": K_FINE,
            "max_iter_fine": MAX_ITER_FINE,
            "convergence": "current-iteration maximum parameter change < 1e-4",
            "rho_updated_from_first_EM_iteration": model.endswith("free"),
        },
        "modelfit": modelfit,
        "cov_est": fit.get("cov_est"),
    }
    if protocol_extra:
        summary["nested_fit"] = protocol_extra
    write_json(out_dir / "summary.json", summary)
    write_json(out_dir / "technical.json", fit.get("technical", {}))
    with (out_dir / "fit.pkl").open("wb") as stream:
        pickle.dump(fit, stream, protocol=pickle.HIGHEST_PROTOCOL)
    save_item_parameters(out_dir, fit)

    if "theta_s" in fit and "theta_h" in fit:
        persons = pd.DataFrame(
            {
                "person": np.arange(1, len(fit["theta_s"]) + 1),
                "gamma_eap": fit["theta_s"],
                "theta_eap": fit["theta_h"],
            }
        )
    elif "eap" in fit:
        persons = pd.DataFrame(
            {
                "person": np.arange(1, len(fit["eap"]) + 1),
                "theta_eap": fit["eap"],
                "theta_eap_se": fit.get("eap_se", np.nan),
            }
        )
    else:
        persons = pd.DataFrame()
    persons.to_csv(out_dir / "person_scores.csv", index=False)
    if "W_by_item" in fit:
        pd.DataFrame(
            {"item": np.arange(1, len(fit["W_by_item"]) + 1), "W": fit["W_by_item"]}
        ).to_csv(out_dir / "interaction_W.csv", index=False)


def exact_s3_kwargs(data) -> dict[str, Any]:
    return {
        "P": data.P,
        "N": data.N,
        "m_design": data.m_design,
        "n_design": data.n_design,
        "state_design": data.state_design,
        "response_index": data.response_index,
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


def fit_scrm_core(unit: str, model: str, force: bool, verbose: bool) -> None:
    out_dir = OUTPUT_ROOT / unit / model
    if (out_dir / "summary.json").is_file() and not force:
        print(f"[{unit}] {DISPLAY_NAMES[model]}: cached, skip", flush=True)
        return
    data = load_unit(unit)
    sys.path.insert(0, str(SOURCE_PROJECT))
    if model.startswith("SCRM-h"):
        from estimators.scrm_h.fit_ar import fit_scrm_h as fit_fn
    else:
        from estimators.scrm_r.fit_ar import fit_scrm_r_ar as fit_fn
    est_cov = model.endswith("free")
    print(f"[{unit}] fitting {DISPLAY_NAMES[model]} ...", flush=True)
    started = time.monotonic()
    fit = fit_fn(**exact_s3_kwargs(data), est_cov=est_cov, verbose=verbose)
    fit["modelfit"]["fit_valid"] = bool(fit["modelfit"].get("converged", False))
    runtime = time.monotonic() - started
    save_aggregated_fit(unit, model, fit, out_dir, runtime)
    print(
        f"[{unit}] {DISPLAY_NAMES[model]} complete in {runtime:.1f}s "
        f"valid={int(fit['modelfit']['fit_valid'])}",
        flush=True,
    )


def fit_aggregated(unit: str, model: str, force: bool, verbose: bool) -> None:
    if model in {"SCRM_rho0", "SCRM_free", "SCRM-h_rho0", "SCRM-h_free"}:
        fit_scrm_core(unit, model, force, verbose)
        return
    out_dir = OUTPUT_ROOT / unit / model
    if (out_dir / "summary.json").is_file() and not force:
        print(f"[{unit}] {model}: cached, skip", flush=True)
        return
    data = load_unit(unit)
    sys.path.insert(0, str(SOURCE_PROJECT))
    from analysis.protocol.fit_suite import fit_nrm
    from estimators.scrm_h.fit_ar import fit_scrm_h
    from estimators.scrm_r.fit_ar import fit_scrm_r_ar
    from estimators.scrm_r.fit_ar_int import fit_scrm_r_ar_int

    args = (data.P, data.N, data.m_design, data.n_design, data.state_design, data.response_index)
    started = time.monotonic()
    print(f"[{unit}] fitting {model} ...", flush=True)
    if model == "NRM":
        fit = fit_nrm(data.response_index, work_dir=out_dir / "mirt", ic_only=False)
    elif model in {"SCRM_Interact_free", "SCRM_Interact_rho0"}:
        audit = subprocess.run(
            [sys.executable, str(ROOT / "audit_interaction.py")], capture_output=True, text=True
        )
        if audit.returncode != 0:
            raise RuntimeError(f"interaction audit failed:\n{audit.stdout}\n{audit.stderr}")
        est_cov = model.endswith("free")
        warm_model = "SCRM_free" if est_cov else "SCRM_rho0"
        warm_dir = OUTPUT_ROOT / unit / warm_model
        if not (warm_dir / "fit.pkl").is_file():
            fit_scrm_core(unit, warm_model, force=False, verbose=verbose)
        with (warm_dir / "fit.pkl").open("rb") as stream:
            warm = pickle.load(stream)
        fit = fit_scrm_r_ar_int(
            *args,
            verbose=verbose,
            ar_init={"params": warm["params"], "specs": warm["specs"]},
            K_coarse=K_COARSE,
            K_fine=K_FINE,
            max_iter_coarse=MAX_ITER_COARSE,
            max_iter_fine=MAX_ITER_FINE,
            protect_coarse=MAX_ITER_COARSE,
            tol_change_coarse=PARAMETER_TOLERANCE,
            tol_change_fine=PARAMETER_TOLERANCE,
            accelerate="none",
            stable_iter=1,
            stable_min_hits=1,
            require_both_criteria=False,
            parameter_change_only=True,
            cov_init=float(warm.get("cov_est", 0.0)),
            est_cov=est_cov,
        )
    else:
        raise ValueError(model)
    runtime = time.monotonic() - started
    save_aggregated_fit(unit, model, fit, out_dir, runtime)
    print(f"[{unit}] {model}: complete in {runtime:.1f}s", flush=True)


def fit_mrm(unit: str, force: bool, smoke: bool) -> None:
    out_dir = OUTPUT_ROOT / unit / ("MRM_smoke" if smoke else "MRM")
    if (out_dir / "summary.json").is_file() and not force:
        print(f"[{unit}] {out_dir.name}: cached, skip", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_unit(unit)
    option_binary = data.option_binary
    metadata = data.metadata
    if smoke:
        option_binary = option_binary[:30, :2, :]
        metadata = metadata.iloc[:2].copy()
    masks = np.sum(option_binary * (1 << np.arange(4))[None, None, :], axis=2).astype(int)
    keys = metadata["answer_key"].astype(str).tolist()
    exact_key = np.zeros(masks.shape, dtype=int)
    for item, key in enumerate(keys):
        key_mask = sum(1 << "ABCD".index(option) for option in key)
        exact_key[:, item] = masks[:, item] == key_mask
    payload = {
        "P": int(masks.shape[0]),
        "J": int(masks.shape[1]),
        "O": 4,
        "C": 15,
        "y": masks.tolist(),
        "Z": nonempty_patterns(4).tolist(),
        "exact_key": exact_key.tolist(),
    }
    input_path = out_dir / "stan_data.json"
    write_json(input_path, payload)
    iterations = 40 if smoke else MRM_ITER
    warmup = 20 if smoke else MRM_WARMUP
    command = [
        "Rscript",
        str(STAN_ROOT / "fit_mrm.R"),
        str(input_path),
        str(STAN_ROOT / "mrm.stan"),
        str(out_dir),
        str(MRM_CHAINS),
        str(iterations),
        str(warmup),
        str(MRM_SEED),
        str(min(MRM_CHAINS, os.cpu_count() or 1)),
    ]
    print(f"[{unit}] fitting {'MRM smoke' if smoke else 'MRM'} ...", flush=True)
    subprocess.run(command, check=True)
    if smoke:
        summary = json.loads((out_dir / "summary.json").read_text())
        summary["smoke_only"] = True
        summary["usable_for_inference"] = False
        write_json(out_dir / "summary.json", summary)


def command_check_data() -> None:
    rows = validation_rows(DATA_ROOT)
    frame = pd.DataFrame(rows)
    print(frame.to_string(index=False))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT_ROOT / "data_validation.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("check-data")
    fit_parser = subparsers.add_parser("fit")
    fit_parser.add_argument("--unit", required=True, choices=UNITS)
    fit_parser.add_argument("--models", nargs="+", choices=MODELS, default=list(CORE_MODELS))
    fit_parser.add_argument("--force", action="store_true")
    fit_parser.add_argument("--verbose", action="store_true")
    fit_parser.add_argument("--mrm-smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "check-data":
        command_check_data()
        return
    for model in args.models:
        if model == "MRM":
            fit_mrm(args.unit, args.force, args.mrm_smoke)
        elif model in AGGREGATED_MODELS:
            fit_aggregated(args.unit, model, args.force, args.verbose)


if __name__ == "__main__":
    main()
