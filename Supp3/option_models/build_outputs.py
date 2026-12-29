from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WORKBOOK_DATA = ROOT / "results" / "ana" / "E" / "workbook_data"
INTERACTION = ROOT / "results" / "ana" / "E" / "interaction_analysis"
sys.path.insert(0, str(HERE.parents[1] / "shared"))


def partial_correlation(x: np.ndarray, y: np.ndarray, control: np.ndarray) -> float:
    design = np.column_stack([np.ones(control.size), control])
    residual_x = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    residual_y = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    return float(np.corrcoef(residual_x, residual_y)[0, 1])


def association_rows(
    unit: str,
    model: str,
    latent_name: str,
    latent_meaning: str,
    values: np.ndarray,
    observed: pd.DataFrame,
) -> list[dict]:
    rows = []
    for score in ("s", "h", "w", "r"):
        rows.append(
            {
                "unit": unit,
                "model": model,
                "latent_variable": latent_name,
                "latent_meaning": latent_meaning,
                "association": f"r(latent, mean_{score})",
                "value": float(np.corrcoef(values, observed[f"mean_{score}"])[0, 1]),
            }
        )
    for target, control in (("s", "r"), ("r", "s"), ("h", "w"), ("w", "h")):
        rows.append(
            {
                "unit": unit,
                "model": model,
                "latent_variable": latent_name,
                "latent_meaning": latent_meaning,
                "association": f"r(latent, mean_{target} | mean_{control})",
                "value": partial_correlation(
                    values,
                    observed[f"mean_{target}"].to_numpy(),
                    observed[f"mean_{control}"].to_numpy(),
                ),
            }
        )
    return rows


def collect_latent_associations() -> pd.DataFrame:
    base = pd.read_csv(WORKBOOK_DATA / "person_scores.csv")
    base["mean_w"] = base["mean_s"] - base["mean_h"]
    rows = []
    baseline_models = {
        "SCRM": [
            ("phi", "selection breadth", "SCRM_phi"),
            ("theta", "relative correctness", "SCRM_theta"),
        ],
        "SCRM-h": [
            ("phi", "selection breadth under overlapping s-h channels", "SCRM-h_phi"),
            ("theta", "correct selection under overlapping s-h channels", "SCRM-h_theta"),
        ],
        "NRM": [("theta", "general nominal-response dimension", "NRM_theta")],
        "DI-2PL": [("theta", "dichotomous exact-correctness dimension", "DI-2PL_theta")],
        "TF-GPCM": [("theta", "multiple true-false score dimension", "TF-GPCM_theta")],
    }
    for unit in ("Unit1", "Unit2"):
        observed = base[base["unit"] == unit].reset_index(drop=True)
        for model, definitions in baseline_models.items():
            for latent, meaning, column in definitions:
                rows.extend(
                    association_rows(
                        unit,
                        model,
                        latent,
                        meaning,
                        observed[column].to_numpy(),
                        observed,
                    )
                )

        fit_dir = INTERACTION / "fits" / unit
        for file_stem, display in (
            ("common_bilinear_interaction", "SCRM common interaction"),
            ("item_specific_bilinear_interaction", "SCRM item interactions"),
            ("r_channel_modulation_by_s", "SCRM r-by-s modulation"),
        ):
            with (fit_dir / f"{file_stem}.pkl").open("rb") as stream:
                fit = pickle.load(stream)
            rows.extend(
                association_rows(
                    unit,
                    display,
                    "phi",
                    "selection breadth",
                    np.asarray(fit["theta_s"]),
                    observed,
                )
            )
            rows.extend(
                association_rows(
                    unit,
                    display,
                    "theta",
                    "relative correctness",
                    np.asarray(fit["theta_h"]),
                    observed,
                )
            )

        hw = pd.read_csv(HERE / "hw_irtree" / unit / "person_scores.csv")
        rows.extend(
            association_rows(
                unit,
                "h-w IRTree",
                "theta_h",
                "correct-selection continuation",
                hw["theta_h"].to_numpy(),
                observed,
            )
        )
        rows.extend(
            association_rows(
                unit,
                "h-w IRTree",
                "theta_w",
                "incorrect-selection continuation",
                hw["theta_w"].to_numpy(),
                observed,
            )
        )
        for model in ("Bo", "MRM"):
            option = pd.read_csv(
                HERE / "exact_option_mml" / unit / model / "person_scores.csv"
            )
            rows.extend(
                association_rows(
                    unit,
                    model,
                    "theta",
                    "general option-response dimension",
                    option["theta"].to_numpy(),
                    observed,
                )
            )

        for model, folder in (("MRM MCMC", "MRM"), ("MRM-LD MCMC", "MRM_LD")):
            path = HERE / "option_mcmc" / unit / folder / "theta_posterior.csv"
            if path.is_file():
                values = pd.read_csv(path)["mean"].to_numpy()
                if np.corrcoef(values, observed["mean_r"])[0, 1] < 0:
                    values = -values
                rows.extend(
                    association_rows(
                        unit,
                        model,
                        "theta",
                        "general option-response dimension",
                        values,
                        observed,
                    )
                )
    return pd.DataFrame(rows)


def collect_partial_association_summary(latent: pd.DataFrame) -> pd.DataFrame:
    association_names = {
        "r(latent, mean_s | mean_r)": "r_s_given_r",
        "r(latent, mean_r | mean_s)": "r_r_given_s",
        "r(latent, mean_h | mean_w)": "r_h_given_w",
        "r(latent, mean_w | mean_h)": "r_w_given_h",
    }
    selected = latent[latent["association"].isin(association_names)].copy()
    selected["association"] = selected["association"].map(association_names)
    summary = selected.pivot(
        index=["unit", "model", "latent_variable", "latent_meaning"],
        columns="association",
        values="value",
    ).reset_index()
    for correlation in association_names.values():
        summary[f"{correlation}_R2"] = summary[correlation] ** 2
    columns = ["unit", "model", "latent_variable", "latent_meaning"]
    for correlation in association_names.values():
        columns.extend([correlation, f"{correlation}_R2"])
    return summary[columns].sort_values(["unit", "model", "latent_variable"])


def collect_exact_fit() -> pd.DataFrame:
    count = pd.read_csv(HERE / "count_model_fit_comparison.csv")
    rows = []
    for _, row in count.iterrows():
        rows.append(
            {
                "unit": row["unit"],
                "model": row["model"],
                "estimation": "MML-EM",
                "exact_pattern_assumption": "uniform combinations within each (h,w) state",
                "q": row["q"],
                "minus2LL": row["exact_pattern_minus2LL_under_exchangeability"],
                "AIC": row["exact_pattern_AIC_under_exchangeability"],
                "BIC": row["exact_pattern_BIC_under_exchangeability"],
                "CAIC": row["exact_pattern_CAIC_under_exchangeability"],
                "converged": row["converged"],
            }
        )
    for unit in ("Unit1", "Unit2"):
        for model in ("Bo", "MRM"):
            summary = json.loads(
                (HERE / "exact_option_mml" / unit / model / "summary.json").read_text()
            )
            rows.append(
                {
                    "unit": unit,
                    "model": model,
                    "estimation": "MML-EM",
                    "exact_pattern_assumption": "direct exact-pattern model",
                    "q": summary["param_count"],
                    "minus2LL": summary["-2LL"],
                    "AIC": summary["AIC"],
                    "BIC": summary["BIC"],
                    "CAIC": summary["CAIC"],
                    "converged": summary["converged"],
                }
            )
    return pd.DataFrame(rows).sort_values(["unit", "BIC"])


def collect_mcmc() -> pd.DataFrame:
    rows = []
    for unit in ("Unit1", "Unit2"):
        for model, folder in (("MRM", "MRM"), ("MRM-LD", "MRM_LD")):
            path = HERE / "option_mcmc" / unit / folder / "summary.json"
            if path.is_file():
                summary = json.loads(path.read_text())
                rows.append({"unit": unit, **summary})
    columns = [
        "unit", "model", "chains", "iterations_per_chain", "warmup_per_chain",
        "max_rhat", "min_neff", "divergences", "max_treedepth_hits",
        "elpd_loo", "p_loo", "looic", "elpd_waic", "p_waic", "waic",
    ]
    return pd.DataFrame(rows, columns=columns)


def write_model_definitions() -> None:
    definitions = [
        {
            "model": "SCRM",
            "estimation": "MML-EM; EAP scores",
            "observation_space": "nonempty (h,w) count states",
            "dimensions": 2,
            "structure": "additive s=h+w and r=h-w channels",
            "fit_comparison": "direct within count space; exchangeability lift for exact-pattern sensitivity",
        },
        {
            "model": "SCRM-h",
            "estimation": "MML-EM; EAP scores",
            "observation_space": "nonempty (h,w) count states",
            "dimensions": 2,
            "structure": "additive s=h+w and h channels",
            "fit_comparison": "direct within count space",
        },
        {
            "model": "SCRM common interaction",
            "estimation": "MML-EM; EAP scores; profiled interaction grid",
            "observation_space": "nonempty (h,w) count states",
            "dimensions": 2,
            "structure": "single common bilinear phi-by-theta interaction",
            "fit_comparison": "direct with SCRM",
        },
        {
            "model": "SCRM item interactions",
            "estimation": "MML-EM; EAP scores",
            "observation_space": "nonempty (h,w) count states",
            "dimensions": 2,
            "structure": "item-specific bilinear phi-by-theta interactions",
            "fit_comparison": "direct with SCRM",
        },
        {
            "model": "SCRM r-by-s modulation",
            "estimation": "MML-EM; EAP scores",
            "observation_space": "nonempty (h,w) count states",
            "dimensions": 2,
            "structure": "r-channel loading varies by observed s level",
            "fit_comparison": "direct with SCRM",
        },
        {
            "model": "NRM",
            "estimation": "mirt MML-EM; EAP scores",
            "observation_space": "nonempty (h,w) count states",
            "dimensions": 1,
            "structure": "unstructured nominal count-state categories",
            "fit_comparison": "direct within count space",
        },
        {
            "model": "h-w IRTree",
            "estimation": "MML-EM; EAP scores",
            "observation_space": "nonempty (h,w) count states",
            "dimensions": 2,
            "structure": "parallel continuation trees for h and w",
            "fit_comparison": "direct with SCRM",
        },
        {
            "model": "Bo",
            "estimation": "common MML-EM sensitivity fit; EAP scores",
            "observation_space": "15 nonempty exact option combinations",
            "dimensions": 1,
            "structure": "option-local-independence model with key-based slope signs",
            "fit_comparison": "direct with MRM; with lifted SCRM only under exchangeability",
        },
        {
            "model": "MRM",
            "estimation": "MML-EM/EAP and Bayesian MCMC/posterior mean",
            "observation_space": "15 nonempty exact option combinations",
            "dimensions": 1,
            "structure": "unrestricted option attractiveness",
            "fit_comparison": "direct with Bo; with lifted SCRM only under exchangeability",
        },
        {
            "model": "MRM-LD",
            "estimation": "Bayesian MCMC; posterior mean theta",
            "observation_space": "15 nonempty exact option combinations",
            "dimensions": "1 + item-person local effect",
            "structure": "MRM plus joint-MCMC correct-versus-incorrect local dependence",
            "fit_comparison": "conditional WAIC/LOO against MRM MCMC only; inspect Pareto-k diagnostics",
        },
        {
            "model": "DI-2PL",
            "estimation": "mirt MML-EM; EAP scores",
            "observation_space": "dichotomous exact-correctness scores",
            "dimensions": 1,
            "structure": "2PL fitted after dichotomous scoring",
            "fit_comparison": "latent associations only; likelihood not comparable across scoring transformations",
        },
        {
            "model": "TF-GPCM",
            "estimation": "mirt MML-EM; EAP scores",
            "observation_space": "multiple true-false scores",
            "dimensions": 1,
            "structure": "GPCM fitted to optionwise correctness totals",
            "fit_comparison": "latent associations only; likelihood not comparable across scoring transformations",
        },
    ]
    pd.DataFrame(definitions).to_csv(HERE / "model_definitions.csv", index=False)


def main() -> None:
    latent = collect_latent_associations()
    latent.to_csv(HERE / "latent_associations.csv", index=False)
    partial = collect_partial_association_summary(latent)
    partial.to_csv(HERE / "partial_association_comparison.csv", index=False)
    collect_exact_fit().to_csv(HERE / "exact_pattern_fit_comparison.csv", index=False)
    collect_mcmc().to_csv(HERE / "mcmc_fit_comparison.csv", index=False)
    write_model_definitions()
    sheets = {}
    source_files = {
        "Model Definitions": HERE / "model_definitions.csv",
        "Count Fit": HERE / "count_model_fit_comparison.csv",
        "Exact Pattern Fit": HERE / "exact_pattern_fit_comparison.csv",
        "Latent Associations": HERE / "latent_associations.csv",
        "Partial Associations": HERE / "partial_association_comparison.csv",
        "Interaction Fit": INTERACTION / "model_fit_comparison.csv",
        "Score Stability": INTERACTION / "latent_score_stability.csv",
        "Interaction Diagnostics": INTERACTION / "bilinear_item_diagnostics.csv",
        "Channel Modulation": INTERACTION / "channel_modulation_parameters.csv",
        "MCMC Fit": HERE / "mcmc_fit_comparison.csv",
        "MCMC Diagnostics": HERE / "mcmc_diagnostics.csv",
        "MRM-LD Local Effects": HERE / "mrm_ld_a_star.csv",
    }
    for name, path in source_files.items():
        frame = pd.read_csv(path)
        frame = frame.replace({np.nan: None})
        sheets[name] = {
            "columns": frame.columns.tolist(),
            "rows": frame.astype(object).where(pd.notnull(frame), None).values.tolist(),
        }
    parameter_frames = []
    exact_parameter_frames = []
    for unit in ("Unit1", "Unit2"):
        parameter_frames.append(
            pd.read_csv(HERE / "hw_irtree" / unit / "item_parameters.csv")
        )
        for model in ("Bo", "MRM"):
            exact_parameter_frames.append(
                pd.read_csv(
                    HERE / "exact_option_mml" / unit / model / "item_parameters.csv"
                )
            )
    for name, frame in (
        ("h-w Tree Parameters", pd.concat(parameter_frames, ignore_index=True)),
        ("Option Parameters", pd.concat(exact_parameter_frames, ignore_index=True)),
    ):
        sheets[name] = {
            "columns": frame.columns.tolist(),
            "rows": frame.astype(object).where(pd.notnull(frame), None).values.tolist(),
        }
    payload = {
        "title": "Appendix D Multiple-Model Empirical Comparison",
        "generated_from": "Empirical Test Units 1 and 2 (P=917)",
        "comparison_rule": (
            "Only models on the same observation space and estimation scale are ranked together. "
            "Count-state models are compared directly; exact-pattern sensitivity values for these "
            "models assume uniform option combinations within each (h,w) state; MCMC MRM and "
            "MRM-LD are compared using conditional WAIC/LOO with Pareto-k diagnostics."
        ),
        "sheets": sheets,
    }
    (HERE / "workbook_payload.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
