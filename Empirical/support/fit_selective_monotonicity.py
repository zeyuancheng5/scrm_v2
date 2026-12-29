"""Fit SCRM variants that relax R monotonicity only at empirical boundaries."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time

import numpy as np
import pandas as pd

from data_loader import load_unit
from emp_config import OUTPUT_ROOT, SOURCE_PROJECT, UNITS
from fit_relaxed_monotonicity import OUT, _increment_rows, _jitter_params
from run_models import save_aggregated_fit

sys.path.insert(0, str(SOURCE_PROJECT))

from estimators.scrm_r.fit_partial_relaxed import fit_scrm_r_partial_relaxed  # noqa: E402


def boundary_indices(constrained, mode: str):
    selected = []
    for beta, spec in zip(constrained["params"], constrained["specs"]):
        zero_indices = np.flatnonzero(np.diff(np.asarray(beta)[spec.R_slice]) <= 1e-6)
        if mode == "boundary_steps":
            selected.append(tuple(int(index) for index in zero_indices))
        elif mode == "flagged_items":
            selected.append(tuple(range(spec.n_r - 1)) if zero_indices.size else ())
        else:
            raise ValueError(mode)
    return selected


def fit_variant(unit: str, mode: str, starts: int, force: bool, verbose: bool):
    name = f"SCRM_{mode}_free"
    out_dir = OUT / unit / name
    if (out_dir / "summary.json").exists() and not force:
        return
    data = load_unit(unit)
    with (OUTPUT_ROOT / unit / "SCRM_free" / "fit.pkl").open("rb") as stream:
        constrained = pickle.load(stream)
    unrestricted = boundary_indices(constrained, mode)
    candidates = []
    started = time.monotonic()
    for start in range(starts):
        initial = constrained["params"] if start == 0 else _jitter_params(
            constrained["params"], constrained["specs"], 20260900 + 100 * UNITS.index(unit) + 10 * (mode == "flagged_items") + start
        )
        fit = fit_scrm_r_partial_relaxed(
            data.P,
            data.N,
            data.m_design,
            data.n_design,
            data.state_design,
            data.response_index,
            unrestricted_by_item=unrestricted,
            params_init=initial,
            cov_init=float(constrained["cov_est"]),
            est_cov=True,
            K=31,
            max_iter=500,
            verbose=verbose,
        )
        candidates.append(fit)
        print(f"[{unit} {mode}] start={start} LL={fit['modelfit']['LogLik']:.6f}", flush=True)
    valid = [fit for fit in candidates if fit["modelfit"]["converged"]]
    best = max(valid or candidates, key=lambda fit: fit["modelfit"]["LogLik"])
    best["modelfit"]["fit_valid"] = bool(best["modelfit"]["converged"])
    save_aggregated_fit(unit, name, best, out_dir, time.monotonic() - started)
    pd.DataFrame(_increment_rows(unit, name, best["params"], best["specs"])).to_csv(
        out_dir / "channel_increments.csv", index=False
    )
    pd.DataFrame(
        [
            {"unit": unit, "mode": mode, "start": index, **fit["modelfit"], "rho_hat": fit["cov_est"]}
            for index, fit in enumerate(candidates)
        ]
    ).to_csv(out_dir / "starts.csv", index=False)
    scores = pd.DataFrame(
        {
            "person": np.arange(1, data.P + 1),
            "phi_constrained": constrained["theta_s"],
            "theta_constrained": constrained["theta_h"],
            "phi_selective": best["theta_s"],
            "theta_selective": best["theta_h"],
        }
    )
    scores.to_csv(out_dir / "score_comparison.csv", index=False)


def collect_summary():
    rows = []
    for unit in UNITS:
        constrained = json.loads((OUTPUT_ROOT / unit / "SCRM_free" / "summary.json").read_text())
        with (OUTPUT_ROOT / unit / "SCRM_free" / "fit.pkl").open("rb") as stream:
            constrained_fit_object = pickle.load(stream)
        full = json.loads((OUT / unit / "SCRM_relaxed_free" / "summary.json").read_text())
        for mode in ("boundary_steps", "flagged_items"):
            name = f"SCRM_{mode}_free"
            directory = OUT / unit / name
            summary = json.loads((directory / "summary.json").read_text())
            increments = pd.read_csv(directory / "channel_increments.csv")
            r_increments = increments[increments.channel == "r"]
            scores = pd.read_csv(directory / "score_comparison.csv")
            unrestricted = boundary_indices(constrained_fit_object, mode)
            rows.append(
                {
                    "unit": unit,
                    "model": mode,
                    "flagged_item_n": int(sum(bool(indices) for indices in unrestricted)),
                    "released_increment_n": int(sum(len(indices) for indices in unrestricted)),
                    "q": summary["modelfit"]["param_count"],
                    "neg2LL": summary["modelfit"]["-2LL"],
                    "gain_vs_monotone": constrained["modelfit"]["-2LL"] - summary["modelfit"]["-2LL"],
                    "remaining_gain_to_full_relaxed": summary["modelfit"]["-2LL"] - full["modelfit"]["-2LL"],
                    "rho_hat": summary["cov_est"],
                    "negative_r_n": int((r_increments.increment < -1e-6).sum()),
                    "r_phi_scores": scores[["phi_constrained", "phi_selective"]].corr().iloc[0, 1],
                    "r_theta_scores": scores[["theta_constrained", "theta_selective"]].corr().iloc[0, 1],
                    "converged": int(summary["modelfit"]["converged"]),
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "selective_fit_summary.csv", index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Selective empirical R monotonicity sensitivity")
    parser.add_argument("--starts", type=int, default=5)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    for unit in UNITS:
        for mode in ("boundary_steps", "flagged_items"):
            fit_variant(unit, mode, args.starts, args.force, args.verbose)
    collect_summary()
    print(pd.read_csv(OUT / "selective_fit_summary.csv").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
