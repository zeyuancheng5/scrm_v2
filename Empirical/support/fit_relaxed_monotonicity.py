"""Empirical sensitivity fit allowing nonmonotone SCRM channel sequences."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import load_unit
from emp_config import OUTPUT_ROOT, SOURCE_PROJECT, UNITS
from run_models import exact_s3_kwargs, json_value, save_aggregated_fit

sys.path.insert(0, str(SOURCE_PROJECT))

from estimators.scrm_r.fit_relaxed import fit_scrm_r_relaxed  # noqa: E402

OUT = OUTPUT_ROOT.parent / "monotonicity_sensitivity"


def _jitter_params(params, specs, seed: int, scale: float = 0.05):
    rng = np.random.default_rng(seed)
    out = []
    for beta, spec in zip(params, specs):
        changed = np.asarray(beta, dtype=np.float64).copy()
        for channel_slice in (spec.b_slice, spec.A_slice, spec.R_slice):
            noise = rng.normal(0.0, scale, channel_slice.stop - channel_slice.start)
            noise -= noise.mean()
            changed[channel_slice] += noise
        out.append(changed)
    return out


def _increment_rows(unit: str, model: str, params, specs):
    rows = []
    for item, (beta, spec) in enumerate(zip(params, specs), start=1):
        for channel, levels, values in (
            ("s", np.arange(1, spec.n_a + 1), np.asarray(beta)[spec.A_slice]),
            ("r", spec.r_levels, np.asarray(beta)[spec.R_slice]),
        ):
            for index, difference in enumerate(np.diff(values)):
                rows.append(
                    {
                        "unit": unit,
                        "model": model,
                        "item": item,
                        "channel": channel,
                        "lower_level": int(levels[index]),
                        "upper_level": int(levels[index + 1]),
                        "increment": float(difference),
                        "negative": int(difference < -1e-6),
                        "zero_or_boundary": int(abs(difference) <= 1e-6),
                    }
                )
    return rows


def fit_unit(unit: str, starts: int, force: bool, verbose: bool):
    unit_out = OUT / unit / "SCRM_relaxed_free"
    if (unit_out / "summary.json").exists() and not force:
        print(f"[{unit}] relaxed sensitivity cached", flush=True)
        return
    data = load_unit(unit)
    constrained_dir = OUTPUT_ROOT / unit / "SCRM_free"
    with (constrained_dir / "fit.pkl").open("rb") as stream:
        constrained = pickle.load(stream)

    candidates = []
    started = time.monotonic()
    for start in range(starts):
        initial = constrained["params"] if start == 0 else _jitter_params(
            constrained["params"], constrained["specs"], 20260828 + 100 * UNITS.index(unit) + start
        )
        fit = fit_scrm_r_relaxed(
            **{
                key: value
                for key, value in exact_s3_kwargs(data).items()
                if key in {"P", "N", "m_design", "n_design", "state_design", "response_index"}
            },
            params_init=initial,
            cov_init=float(constrained.get("cov_est", 0.0)),
            est_cov=True,
            K=31,
            max_iter=500,
            verbose=verbose,
        )
        candidates.append(fit)
        print(
            f"[{unit}] start={start} LL={fit['modelfit']['LogLik']:.6f} "
            f"conv={int(fit['modelfit']['converged'])}",
            flush=True,
        )
    valid = [fit for fit in candidates if fit["modelfit"]["converged"]]
    best = max(valid or candidates, key=lambda fit: fit["modelfit"]["LogLik"])
    best["modelfit"]["fit_valid"] = bool(best["modelfit"]["converged"])
    runtime = time.monotonic() - started
    save_aggregated_fit(unit, "SCRM_relaxed_free", best, unit_out, runtime)

    increments = []
    increments.extend(_increment_rows(unit, "SCRM_free", constrained["params"], constrained["specs"]))
    increments.extend(_increment_rows(unit, "SCRM_relaxed_free", best["params"], best["specs"]))
    pd.DataFrame(increments).to_csv(unit_out / "channel_increments.csv", index=False)
    start_rows = [
        {
            "unit": unit,
            "start": index,
            **fit["modelfit"],
            "rho_hat": fit["cov_est"],
        }
        for index, fit in enumerate(candidates)
    ]
    pd.DataFrame(start_rows).to_csv(unit_out / "starts.csv", index=False)

    constrained_scores = pd.DataFrame(
        {"phi_constrained": constrained["theta_s"], "theta_constrained": constrained["theta_h"]}
    )
    relaxed_scores = pd.DataFrame(
        {"phi_relaxed": best["theta_s"], "theta_relaxed": best["theta_h"]}
    )
    scores = pd.concat([constrained_scores, relaxed_scores], axis=1)
    scores.insert(0, "person", np.arange(1, len(scores) + 1))
    scores.to_csv(unit_out / "score_comparison.csv", index=False)
    correlations = scores.drop(columns="person").corr()
    correlations.to_csv(unit_out / "score_correlations.csv")


def collect_summary():
    rows = []
    increment_rows = []
    for unit in UNITS:
        relaxed_dir = OUT / unit / "SCRM_relaxed_free"
        constrained_summary = json.loads((OUTPUT_ROOT / unit / "SCRM_free" / "summary.json").read_text())
        relaxed_summary = json.loads((relaxed_dir / "summary.json").read_text())
        constrained_fit = constrained_summary["modelfit"]
        relaxed_fit = relaxed_summary["modelfit"]
        increments = pd.read_csv(relaxed_dir / "channel_increments.csv")
        corr = pd.read_csv(relaxed_dir / "score_correlations.csv", index_col=0)
        row = {
            "unit": unit,
            "q_constrained": constrained_fit["param_count"],
            "q_relaxed": relaxed_fit["param_count"],
            "neg2LL_constrained": constrained_fit["-2LL"],
            "neg2LL_relaxed": relaxed_fit["-2LL"],
            "delta_neg2LL_relaxed_minus_constrained": relaxed_fit["-2LL"] - constrained_fit["-2LL"],
            "AIC_constrained": constrained_fit["AIC"],
            "AIC_relaxed": relaxed_fit["AIC"],
            "BIC_constrained": constrained_fit["BIC"],
            "BIC_relaxed": relaxed_fit["BIC"],
            "rho_constrained": constrained_summary["cov_est"],
            "rho_relaxed": relaxed_summary["cov_est"],
            "r_phi_scores": corr.loc["phi_constrained", "phi_relaxed"],
            "r_theta_scores": corr.loc["theta_constrained", "theta_relaxed"],
            "converged_relaxed": int(relaxed_fit["converged"]),
        }
        for channel in ("s", "r"):
            selected = increments[(increments.model == "SCRM_relaxed_free") & (increments.channel == channel)]
            row[f"{channel}_negative_n"] = int(selected.negative.sum())
            row[f"{channel}_increment_n"] = int(len(selected))
            row[f"{channel}_negative_min"] = float(selected.increment.min())
        rows.append(row)
        increment_rows.append(increments)
    pd.DataFrame(rows).to_csv(OUT / "fit_summary.csv", index=False)
    pd.concat(increment_rows, ignore_index=True).to_csv(OUT / "channel_increments_all.csv", index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fit relaxed empirical SCRM")
    parser.add_argument("--starts", type=int, default=5)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    for unit in UNITS:
        fit_unit(unit, args.starts, args.force, args.verbose)
    collect_summary()
    print(pd.read_csv(OUT / "fit_summary.csv").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
