from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WORKBOOK_DATA = ROOT / "results" / "ana" / "E" / "workbook_data"


def orient_to_r(values: np.ndarray, mean_r: np.ndarray) -> np.ndarray:
    if np.corrcoef(values, mean_r)[0, 1] < 0:
        return -values
    return values


def gamma_person_means(unit: str, persons: int) -> np.ndarray:
    path = HERE / "option_mcmc" / unit / "MRM_LD" / "posterior_summary.csv"
    summary = pd.read_csv(path)
    gamma = summary[summary["parameter"].str.startswith("gamma[")].copy()
    indices = gamma["parameter"].str.extract(r"gamma\[(\d+),(\d+)\]").astype(int)
    gamma["person"] = indices[0].to_numpy()
    result = gamma.groupby("person", sort=True)["mean"].mean().to_numpy()
    if result.size != persons:
        raise ValueError(f"Expected {persons} gamma summaries for {unit}, found {result.size}")
    return result


def collect_scores(unit: str, observed: pd.DataFrame) -> list[tuple[str, str, np.ndarray]]:
    scores = [
        ("SCRM-h", r"$\hat\phi$", observed["SCRM-h_phi"].to_numpy()),
        ("SCRM-h", r"$\hat\theta$", observed["SCRM-h_theta"].to_numpy()),
        ("NRM", r"$\hat\theta$", observed["NRM_theta"].to_numpy()),
        ("DI-2PL", r"$\hat\theta$", observed["DI-2PL_theta"].to_numpy()),
        ("TF-GPCM", r"$\hat\theta$", observed["TF-GPCM_theta"].to_numpy()),
    ]
    tree = pd.read_csv(HERE / "hw_irtree" / unit / "person_scores.csv")
    scores.extend(
        [
            ("h-w IRTree", r"$\hat\theta_h$", tree["theta_h"].to_numpy()),
            ("h-w IRTree", r"$\hat\theta_w$", tree["theta_w"].to_numpy()),
        ]
    )
    for model in ("Bo", "MRM"):
        option = pd.read_csv(HERE / "exact_option_mml" / unit / model / "person_scores.csv")
        scores.append((model, r"$\hat\theta$", option["theta"].to_numpy()))

    for model, folder in (("MRM MCMC", "MRM"), ("MRM-LD", "MRM_LD")):
        theta = pd.read_csv(HERE / "option_mcmc" / unit / folder / "theta_posterior.csv")[
            "mean"
        ].to_numpy()
        scores.append(
            (model, r"$\hat\theta$", orient_to_r(theta, observed["mean_r"].to_numpy()))
        )
    scores.append(
        (
            "MRM-LD",
            r"$\bar\gamma$",
            gamma_person_means(unit, observed.shape[0]),
        )
    )
    return scores


def main() -> None:
    base = pd.read_csv(WORKBOOK_DATA / "person_scores.csv")
    rows = []
    for unit in ("Unit1", "Unit2"):
        observed = base[base["unit"] == unit].reset_index(drop=True)
        reference_phi = observed["SCRM_phi"].to_numpy()
        reference_theta = observed["SCRM_theta"].to_numpy()
        reference_nrm = observed["NRM_theta"].to_numpy()
        for score, values in (
            (r"$\hat\phi$", reference_phi),
            (r"$\hat\theta$", reference_theta),
        ):
            rows.append(
                {
                    "unit": unit,
                    "model": "SCRM",
                    "score": score,
                    "correlation_with_SCRM_phi": np.corrcoef(values, reference_phi)[0, 1],
                    "correlation_with_SCRM_theta": np.corrcoef(values, reference_theta)[0, 1],
                    "correlation_with_NRM": np.corrcoef(values, reference_nrm)[0, 1],
                }
            )
        for model, score, values in collect_scores(unit, observed):
            rows.append(
                {
                    "unit": unit,
                    "model": model,
                    "score": score,
                    "correlation_with_SCRM_phi": np.corrcoef(values, reference_phi)[0, 1],
                    "correlation_with_SCRM_theta": np.corrcoef(values, reference_theta)[0, 1],
                    "correlation_with_NRM": np.corrcoef(values, reference_nrm)[0, 1],
                }
            )
    output = pd.DataFrame(rows)
    output.to_csv(HERE / "cross_model_score_correlations.csv", index=False)

    unit1 = base[base["unit"] == "Unit1"].reset_index(drop=True)
    unit2 = base[base["unit"] == "Unit2"].reset_index(drop=True)
    cross_unit_rows = []
    for unit1_score in ("SCRM_phi", "SCRM_theta"):
        for unit2_score in ("SCRM_phi", "SCRM_theta"):
            cross_unit_rows.append(
                {
                    "unit1_score": unit1_score,
                    "unit2_score": unit2_score,
                    "correlation": unit1[unit1_score].corr(unit2[unit2_score]),
                }
            )
    pd.DataFrame(cross_unit_rows).to_csv(
        HERE / "scrm_cross_unit_correlations.csv", index=False
    )

    comparable_scores = {
        "SCRM_phi": "SCRM_phi",
        "SCRM_theta": "SCRM_theta",
        "NRM": "NRM_theta",
        "DI-2PL": "DI-2PL_theta",
        "TF-GPCM": "TF-GPCM_theta",
    }
    same_score_rows = []
    for model, column in comparable_scores.items():
        same_score_rows.append(
            {
                "model": model,
                "unit1_score": column,
                "unit2_score": column,
                "correlation": unit1[column].corr(unit2[column]),
            }
        )
    pd.DataFrame(same_score_rows).to_csv(
        HERE / "cross_unit_score_correlations.csv", index=False
    )


if __name__ == "__main__":
    main()
