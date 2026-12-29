from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "shared"
sys.path.insert(0, str(SOURCE))

from config import homogeneous_design  # noqa: E402
from estimators.scrm_r.fit import _em_loop_cached  # noqa: E402
from estimators.scrm_r.models_ar import make_scrm_r_specs  # noqa: E402
import estimators.scrm_r.mstep as mstep_module  # noqa: E402
from estimators.scrm_r.reparam_ar import free_bounds_ar as standard_bounds  # noqa: E402


OUTPUT = Path(__file__).resolve().parent / "sparse_handling_examples"

INTERCEPT_CASES = (
    ("extreme", "5-4", "rep0028", 5, 6),
    ("median", "6-4", "rep0098", 17, 1),
    ("mild", "6-3", "rep0047", 7, 7),
)
INTERCEPT_LOWER_BOUNDS = (-15.0, -10.0, -7.0, -5.0)

MERGE_CASES = (
    ("missing_s", "5-4", "rep0006", 17, "s", 3),
    ("missing_r", "5-4", "rep0037", 1, "r", 0),
)


def correlation(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.corrcoef(first, second)[0, 1])


def replication_dir(nm: str, replication: str) -> Path:
    return ROOT / "shared" / "output" / "sim" / "S2" / "raw" / nm / "layerL3" / replication


def load_case(nm: str, replication: str):
    directory = replication_dir(nm, replication)
    with (directory / "meta.json").open() as stream:
        meta = json.load(stream)
    m_design, n_design, state_design = homogeneous_design(
        int(meta["N"]), int(meta["m"]), int(meta["n"])
    )
    response_index = np.load(directory / "response_index.npy")
    parameters = [
        np.load(directory / f"param_hat_{item}.npy") for item in range(int(meta["N"]))
    ]
    true_parameters = [
        np.load(directory / f"param_true_{item}.npy") for item in range(int(meta["N"]))
    ]
    return directory, meta, m_design, n_design, state_design, response_index, parameters, true_parameters


def sensitivity_bounds(spec, free_map):
    bounds = list(standard_bounds(spec, free_map))
    number_intercepts = int(free_map.b_map.free_idx.size)
    for state_index, lower_bound in getattr(spec, "intercept_lower_bounds", {}).items():
        positions = np.flatnonzero(free_map.b_map.free_idx == int(state_index))
        if positions.size != 1:
            raise ValueError("The selected state must be a directly free intercept coordinate")
        bounds[int(positions[0])] = (float(lower_bound), None)
    for increment_index in getattr(spec, "fixed_s_increment_indices", ()):
        bounds[number_intercepts + int(increment_index)] = (0.0, 0.0)
    r_offset = number_intercepts + max(int(spec.n_a) - 1, 0)
    for increment_index in getattr(spec, "fixed_r_increment_indices", ()):
        bounds[r_offset + int(increment_index)] = (0.0, 0.0)
    return bounds


def project_parameters(specs, parameters):
    projected = []
    for spec, parameter in zip(specs, parameters):
        free_map = spec.build_freemap()
        free = free_map.extract(parameter)
        for index, (lower, upper) in enumerate(sensitivity_bounds(spec, free_map)):
            if lower is not None:
                free[index] = max(free[index], lower)
            if upper is not None:
                free[index] = min(free[index], upper)
        projected.append(free_map.embed(free))
    return projected


def fit_variant(nm: str, replication: str, configure):
    (
        directory,
        meta,
        m_design,
        n_design,
        state_design,
        response_index,
        parameters,
        true_parameters,
    ) = load_case(nm, replication)
    baseline_parameters = [parameter.copy() for parameter in parameters]
    specs = make_scrm_r_specs(m_design, n_design, state_design)
    configure(specs)
    parameters = project_parameters(specs, parameters)
    original_bounds = mstep_module.free_bounds_ar
    mstep_module.free_bounds_ar = sensitivity_bounds
    try:
        fitted_parameters, log_likelihood, phi_hat, theta_hat, technical = _em_loop_cached(
            specs,
            parameters,
            response_index,
            31,
            max_iter=500,
            protect_iter=0,
            tol_nll=1e-8,
            tol_change=1e-4,
            parameter_change_only=True,
            mstep_maxiter=50,
            verbose=False,
            accelerate="none",
            cov=0.0,
            est_cov=False,
        )
    finally:
        mstep_module.free_bounds_ar = original_bounds
    baseline_meta = json.load((directory / "fit" / "meta.json").open())
    baseline_phi = np.load(directory / "gamma_hat.npy")
    baseline_theta = np.load(directory / "theta_hat.npy")
    true_phi = np.load(directory / "gamma_true.npy")
    true_theta = np.load(directory / "theta_true.npy")
    parameter_difference = np.concatenate(
        [
            estimate - baseline
            for estimate, baseline in zip(fitted_parameters, baseline_parameters)
        ]
    )
    return {
        "directory": str(directory.relative_to(ROOT)),
        "nm": nm,
        "replication": replication,
        "converged": bool(technical["converged"]),
        "stop_reason": str(technical["stop_reason"]),
        "iterations": int(technical["itertime"]),
        "log_likelihood": float(log_likelihood),
        "baseline_log_likelihood": float(baseline_meta["LogLik"]),
        "delta_log_likelihood": float(log_likelihood - baseline_meta["LogLik"]),
        "phi_correlation_with_baseline": correlation(phi_hat, baseline_phi),
        "theta_correlation_with_baseline": correlation(theta_hat, baseline_theta),
        "phi_correlation_with_truth": correlation(phi_hat, true_phi),
        "theta_correlation_with_truth": correlation(theta_hat, true_theta),
        "parameter_change_rmse": float(np.sqrt(np.mean(parameter_difference**2))),
        "fitted_parameters": fitted_parameters,
        "true_parameters": true_parameters,
        "specs": specs,
    }


def intercept_job(job):
    severity, nm, replication, item, state_index, lower_bound = job

    def configure(specs):
        specs[item - 1].intercept_lower_bounds = {state_index: lower_bound}

    result = fit_variant(nm, replication, configure)
    spec = result.pop("specs")[item - 1]
    fitted_parameters = result.pop("fitted_parameters")
    true_parameters = result.pop("true_parameters")
    baseline_parameter = np.load(replication_dir(nm, replication) / f"param_hat_{item - 1}.npy")
    return {
        "case": severity,
        "item": item,
        "state_index": state_index,
        "state": str(tuple(spec.states[state_index])),
        "lower_bound": lower_bound,
        "baseline_intercept": float(baseline_parameter[state_index]),
        "bounded_intercept": float(fitted_parameters[item - 1][state_index]),
        "true_intercept": float(true_parameters[item - 1][state_index]),
        **result,
    }


def merge_job(job):
    case, nm, replication, item, channel, missing_level, neighbor = job

    def configure(specs):
        spec = specs[item - 1]
        if channel == "s":
            levels = np.arange(1, spec.n + 1)
            position = int(np.flatnonzero(levels == missing_level)[0])
            increment = position - 1 if neighbor == "lower" else position
            spec.fixed_s_increment_indices = (increment,)
        else:
            levels = np.asarray(spec.r_levels)
            position = int(np.flatnonzero(levels == missing_level)[0])
            increment = position - 1 if neighbor == "lower" else position
            spec.fixed_r_increment_indices = (increment,)

    result = fit_variant(nm, replication, configure)
    spec = result.pop("specs")[item - 1]
    fitted_parameters = result.pop("fitted_parameters")
    true_parameters = result.pop("true_parameters")
    baseline_parameters = np.load(
        replication_dir(nm, replication) / f"param_hat_{item - 1}.npy"
    )
    if channel == "s":
        levels = np.arange(1, spec.n + 1)
        estimates = fitted_parameters[item - 1][spec.A_slice]
        baseline_estimates = baseline_parameters[spec.A_slice]
        true_estimates = true_parameters[item - 1][spec.A_slice]
    else:
        levels = np.asarray(spec.r_levels)
        estimates = fitted_parameters[item - 1][spec.R_slice]
        baseline_estimates = baseline_parameters[spec.R_slice]
        true_estimates = true_parameters[item - 1][spec.R_slice]
    position = int(np.flatnonzero(levels == missing_level)[0])
    neighbor_position = position - 1 if neighbor == "lower" else position + 1
    return {
        "case": case,
        "item": item,
        "channel": channel,
        "missing_level": missing_level,
        "merged_with": int(levels[neighbor_position]),
        "baseline_missing_estimate": float(baseline_estimates[position]),
        "baseline_neighbor_estimate": float(baseline_estimates[neighbor_position]),
        "merged_level_estimate": float(estimates[position]),
        "neighbor_level_estimate": float(estimates[neighbor_position]),
        "true_missing_estimate": float(true_estimates[position]),
        "true_neighbor_estimate": float(true_estimates[neighbor_position]),
        **result,
    }


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    intercept_jobs = [
        (*case, lower_bound)
        for case in INTERCEPT_CASES
        for lower_bound in INTERCEPT_LOWER_BOUNDS
    ]
    merge_jobs = [
        (*case, neighbor)
        for case in MERGE_CASES
        for neighbor in ("lower", "upper")
    ]
    with ProcessPoolExecutor(max_workers=8) as executor:
        intercept_results = list(executor.map(intercept_job, intercept_jobs))
        merge_results = list(executor.map(merge_job, merge_jobs))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(intercept_results).to_csv(
        OUTPUT / "intercept_lower_bound_sensitivity.csv", index=False
    )
    pd.DataFrame(merge_results).to_csv(
        OUTPUT / "channel_level_merge_sensitivity.csv", index=False
    )


if __name__ == "__main__":
    main()
