from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RAW = ROOT / "results" / "raw" / "E" / "model_fit_compare"
INTERACTION = ROOT / "results" / "ana" / "E" / "interaction_analysis"
sys.path.insert(0, str(HERE.parents[1] / "Empirical" / "support"))
sys.path.insert(0, str(HERE.parents[1] / "shared"))

from data_loader import load_unit  # noqa: E402


def exact_pattern_constant(data) -> float:
    total = 0.0
    for item, states in enumerate(data.state_design):
        m = int(data.m_design[item])
        distractors = int(data.n_design[item] - m)
        for state_index in data.response_index[:, item]:
            s_count, h_count = states[int(state_index)]
            w_count = s_count - h_count
            multiplicity = math.comb(m, h_count) * math.comb(distractors, w_count)
            total += math.log(multiplicity)
    return total


def trusted_model_row(unit: str, directory: str, display: str) -> dict:
    with (RAW / unit / directory / "fit.pkl").open("rb") as stream:
        fit = pickle.load(stream)
    model_fit = fit["modelfit"]
    log_likelihood = float(model_fit["LogLik"])
    deviance = float(model_fit.get("-2LL", -2.0 * log_likelihood))
    return {
        "unit": unit,
        "model": display,
        "converged": bool(model_fit["converged"]),
        "rho": float(fit.get("cov_est", np.nan)),
        "q": int(model_fit["param_count"]),
        "count_LogLik": log_likelihood,
        "count_minus2LL": deviance,
        "count_AIC": float(model_fit["AIC"]),
        "count_BIC": float(model_fit["BIC"]),
        "count_CAIC": float(model_fit["CAIC"]),
        "last_parameter_change": float(model_fit.get("last_param_change", np.nan)),
    }


def hw_row(unit: str) -> dict:
    path = HERE / "hw_irtree" / unit / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    return {
        "unit": unit,
        "model": "h-w IRTree",
        "converged": bool(summary["converged"]),
        "rho": float(summary["rho_h_w"]),
        "q": int(summary["param_count"]),
        "count_LogLik": float(summary["LogLik"]),
        "count_minus2LL": float(summary["-2LL"]),
        "count_AIC": float(summary["AIC"]),
        "count_BIC": float(summary["BIC"]),
        "count_CAIC": float(summary["CAIC"]),
        "last_parameter_change": float(summary["last_param_change"]),
    }


def interaction_rows() -> list[dict]:
    frame = pd.read_csv(INTERACTION / "model_fit_comparison.csv")
    frame = frame[frame["model"] != "additive SCRM"].copy()
    rows = []
    for _, row in frame.iterrows():
        rows.append(
            {
                "unit": row["unit"],
                "model": row["model"],
                "converged": bool(row["converged"]),
                "rho": float(row["rho"]),
                "q": int(row["q"]),
                "count_LogLik": -0.5 * float(row["minus2LL"]),
                "count_minus2LL": float(row["minus2LL"]),
                "count_AIC": float(row["AIC"]),
                "count_BIC": float(row["BIC"]),
                "count_CAIC": float(row["CAIC"]),
                "last_parameter_change": float(row["last_parameter_change"]),
            }
        )
    return rows


def main() -> None:
    rows = []
    constants = []
    for unit in ("Unit1", "Unit2"):
        data = load_unit(unit)
        constant = exact_pattern_constant(data)
        constants.append(
            {
                "unit": unit,
                "sum_log_within_state_multiplicity": constant,
                "deviance_shift_to_exact_pattern_space": 2.0 * constant,
            }
        )
        rows.extend(
            [
                trusted_model_row(unit, "SCRM_free", "additive SCRM"),
                trusted_model_row(unit, "SCRM-h_free", "SCRM-h"),
                trusted_model_row(unit, "NRM", "NRM"),
                hw_row(unit),
            ]
        )
    rows.extend(interaction_rows())
    frame = pd.DataFrame(rows)
    constant_map = {
        row["unit"]: row["sum_log_within_state_multiplicity"] for row in constants
    }
    persons = {unit: load_unit(unit).P for unit in ("Unit1", "Unit2")}
    frame["exact_pattern_LogLik_under_exchangeability"] = frame.apply(
        lambda row: row["count_LogLik"] - constant_map[row["unit"]], axis=1
    )
    frame["exact_pattern_minus2LL_under_exchangeability"] = (
        -2.0 * frame["exact_pattern_LogLik_under_exchangeability"]
    )
    frame["exact_pattern_AIC_under_exchangeability"] = (
        frame["exact_pattern_minus2LL_under_exchangeability"] + 2.0 * frame["q"]
    )
    frame["exact_pattern_BIC_under_exchangeability"] = frame.apply(
        lambda row: row["exact_pattern_minus2LL_under_exchangeability"]
        + math.log(persons[row["unit"]]) * row["q"],
        axis=1,
    )
    frame["exact_pattern_CAIC_under_exchangeability"] = frame.apply(
        lambda row: row["exact_pattern_minus2LL_under_exchangeability"]
        + (math.log(persons[row["unit"]]) + 1.0) * row["q"],
        axis=1,
    )
    frame.sort_values(["unit", "count_BIC"]).to_csv(
        HERE / "count_model_fit_comparison.csv", index=False
    )
    pd.DataFrame(constants).to_csv(HERE / "exact_pattern_lift_constants.csv", index=False)


if __name__ == "__main__":
    main()
