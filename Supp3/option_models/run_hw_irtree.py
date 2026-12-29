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
sys.path.insert(0, str(HERE.parents[1] / "shared"))
sys.path.insert(0, str(HERE.parents[1] / "Empirical" / "support"))
sys.path.insert(0, str(HERE))

from data_loader import load_unit  # noqa: E402
from hw_irtree import fit_hw_irtree  # noqa: E402


def observed_means(data) -> pd.DataFrame:
    h = np.zeros((data.P, data.N), dtype=np.float64)
    w = np.zeros_like(h)
    for item, states in enumerate(data.state_design):
        state_h = np.asarray([state[1] for state in states], dtype=np.float64)
        state_s = np.asarray([state[0] for state in states], dtype=np.float64)
        h[:, item] = state_h[data.response_index[:, item]]
        w[:, item] = state_s[data.response_index[:, item]] - h[:, item]
    output = pd.DataFrame(
        {
            "mean_h": h.mean(axis=1),
            "mean_w": w.mean(axis=1),
        }
    )
    output["mean_s"] = output["mean_h"] + output["mean_w"]
    output["mean_r"] = output["mean_h"] - output["mean_w"]
    return output


def partial_correlation(x: np.ndarray, y: np.ndarray, control: np.ndarray) -> float:
    design = np.column_stack([np.ones(control.shape[0]), control])
    residual_x = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    residual_y = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    return float(np.corrcoef(residual_x, residual_y)[0, 1])


def latent_rows(unit: str, scores: pd.DataFrame) -> list[dict]:
    rows = []
    observed = ("h", "w", "s", "r")
    for latent in ("theta_h", "theta_w"):
        for score in observed:
            rows.append(
                {
                    "unit": unit,
                    "latent_variable": latent,
                    "association": f"r({latent}, mean_{score})",
                    "value": float(scores[[latent, f"mean_{score}"]].corr().iloc[0, 1]),
                }
            )
        rows.extend(
            [
                {
                    "unit": unit,
                    "latent_variable": latent,
                    "association": f"r({latent}, mean_h | mean_w)",
                    "value": partial_correlation(
                        scores[latent].to_numpy(),
                        scores["mean_h"].to_numpy(),
                        scores["mean_w"].to_numpy(),
                    ),
                },
                {
                    "unit": unit,
                    "latent_variable": latent,
                    "association": f"r({latent}, mean_w | mean_h)",
                    "value": partial_correlation(
                        scores[latent].to_numpy(),
                        scores["mean_w"].to_numpy(),
                        scores["mean_h"].to_numpy(),
                    ),
                },
            ]
        )
    return rows


def run(unit: str, output_root: Path) -> None:
    data = load_unit(unit)
    started = time.monotonic()
    fit = fit_hw_irtree(
        data.P,
        data.N,
        data.m_design,
        data.n_design,
        data.state_design,
        data.response_index,
    )
    runtime = time.monotonic() - started
    output = output_root / unit
    output.mkdir(parents=True, exist_ok=True)
    with (output / "fit.pkl").open("wb") as stream:
        pickle.dump(fit, stream, protocol=pickle.HIGHEST_PROTOCOL)

    scores = observed_means(data)
    scores.insert(0, "person", np.arange(1, data.P + 1))
    scores["theta_h"] = np.asarray(fit["theta_h"], dtype=np.float64)
    scores["theta_w"] = np.asarray(fit["theta_w"], dtype=np.float64)
    scores.to_csv(output / "person_scores.csv", index=False)
    pd.DataFrame(latent_rows(unit, scores)).to_csv(
        output / "latent_associations.csv", index=False
    )

    parameter_rows = []
    for item, (spec, beta) in enumerate(zip(fit["specs"], fit["params"]), start=1):
        for row in spec.parameter_table(beta):
            parameter_rows.append({"unit": unit, "item": item, **row})
    pd.DataFrame(parameter_rows).to_csv(output / "item_parameters.csv", index=False)

    summary = {
        "unit": unit,
        "model": fit["model"],
        "persons": data.P,
        "items": data.N,
        "runtime_seconds": runtime,
        "rho_h_w": fit["cov_est"],
        **fit["modelfit"],
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit", choices=("Unit1", "Unit2"), required=True)
    parser.add_argument("--output", type=Path, default=HERE / "hw_irtree")
    arguments = parser.parse_args()
    run(arguments.unit, arguments.output)
