from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1] / "Empirical" / "support"))
sys.path.insert(0, str(HERE))

from data_loader import load_unit  # noqa: E402
from exact_option_mml import fit_exact_option_model  # noqa: E402
from run_hw_irtree import observed_means, partial_correlation  # noqa: E402


def run(unit: str, model: str) -> None:
    data = load_unit(unit)
    keys = data.metadata["answer_key"].astype(str).tolist()
    started = time.monotonic()
    fit = fit_exact_option_model(
        data.option_binary,
        keys,
        model=model,
        verbose=False,
    )
    runtime = time.monotonic() - started
    output = HERE / "exact_option_mml" / unit / model
    output.mkdir(parents=True, exist_ok=True)
    with (output / "fit.pkl").open("wb") as stream:
        pickle.dump(fit, stream, protocol=pickle.HIGHEST_PROTOCOL)

    scores = observed_means(data)
    scores.insert(0, "person", np.arange(1, data.P + 1))
    scores["theta"] = np.asarray(fit["eap_theta"], dtype=np.float64)
    scores.to_csv(output / "person_scores.csv", index=False)
    association_rows = []
    for score in ("h", "w", "s", "r"):
        association_rows.append(
            {
                "unit": unit,
                "model": model,
                "association": f"r(theta, mean_{score})",
                "value": float(scores[["theta", f"mean_{score}"]].corr().iloc[0, 1]),
            }
        )
    association_rows.extend(
        [
            {
                "unit": unit,
                "model": model,
                "association": "r(theta, mean_s | mean_r)",
                "value": partial_correlation(
                    scores["theta"].to_numpy(),
                    scores["mean_s"].to_numpy(),
                    scores["mean_r"].to_numpy(),
                ),
            },
            {
                "unit": unit,
                "model": model,
                "association": "r(theta, mean_r | mean_s)",
                "value": partial_correlation(
                    scores["theta"].to_numpy(),
                    scores["mean_r"].to_numpy(),
                    scores["mean_s"].to_numpy(),
                ),
            },
        ]
    )
    pd.DataFrame(association_rows).to_csv(output / "latent_associations.csv", index=False)

    parameter_rows = []
    for item, parameter in enumerate(fit["params"], start=1):
        for option, label in enumerate("ABCD"):
            slope = float(parameter[option])
            intercept = float(parameter[4 + option])
            parameter_rows.append(
                {
                    "unit": unit,
                    "model": model,
                    "item": item,
                    "option": label,
                    "is_correct": label in keys[item - 1],
                    "slope": slope,
                    "difficulty": -intercept / slope if model == "Bo" else np.nan,
                    "intercept": intercept,
                }
            )
    pd.DataFrame(parameter_rows).to_csv(output / "item_parameters.csv", index=False)
    summary = {
        "unit": unit,
        "model": model,
        "runtime_seconds": runtime,
        **{key: value for key, value in fit["modelfit"].items() if key != "history"},
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit", choices=("Unit1", "Unit2"), required=True)
    parser.add_argument("--model", choices=("Bo", "MRM"), required=True)
    arguments = parser.parse_args()
    run(arguments.unit, arguments.model)
