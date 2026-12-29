from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from emp_config import AGGREGATED_MODELS, DATA_ROOT, DISPLAY_NAMES, OUTPUT_ROOT, UNITS


def summarize_observed_channels() -> None:
    summary_rows = []
    item_rows = []
    for unit in UNITS:
        unit_root = DATA_ROOT / unit
        selected = pd.read_csv(unit_root / "response_total_selected_s.csv")
        correct = pd.read_csv(unit_root / "response_correct_selected_h.csv")
        relative = pd.read_csv(unit_root / "response_relative_correct_r.csv")
        person = pd.read_csv(unit_root / "person_selection_summary.csv")

        matrices = {"s-h": (selected, correct), "s-r": (selected, relative)}
        for pair, (left, right) in matrices.items():
            pooled_correlation = np.corrcoef(
                left.to_numpy().ravel(), right.to_numpy().ravel()
            )[0, 1]
            centered_left = left - left.mean(axis=0)
            centered_right = right - right.mean(axis=0)
            centered_correlation = np.corrcoef(
                centered_left.to_numpy().ravel(), centered_right.to_numpy().ravel()
            )[0, 1]
            item_correlations = np.array(
                [left[column].corr(right[column]) for column in left.columns]
            )
            person_correlation = person["mean_s"].corr(
                person["mean_h" if pair == "s-h" else "mean_r"]
            )
            summary_rows.extend(
                [
                    {
                        "unit": unit,
                        "aggregation": "pooled_item_responses",
                        "pair": pair,
                        "correlation": pooled_correlation,
                        "n_units": left.size,
                    },
                    {
                        "unit": unit,
                        "aggregation": "within_item_centered_responses",
                        "pair": pair,
                        "correlation": centered_correlation,
                        "n_units": left.size,
                    },
                    {
                        "unit": unit,
                        "aggregation": "mean_item_correlation",
                        "pair": pair,
                        "correlation": item_correlations.mean(),
                        "n_units": len(item_correlations),
                    },
                    {
                        "unit": unit,
                        "aggregation": "fisher_mean_item_correlation",
                        "pair": pair,
                        "correlation": np.tanh(np.arctanh(item_correlations).mean()),
                        "n_units": len(item_correlations),
                    },
                    {
                        "unit": unit,
                        "aggregation": "person_mean_scores",
                        "pair": pair,
                        "correlation": person_correlation,
                        "n_units": len(person),
                    },
                ]
            )

        for item in selected.columns:
            item_rows.append(
                {
                    "unit": unit,
                    "item": item,
                    "n_persons": len(selected),
                    "r_s_h": selected[item].corr(correct[item]),
                    "r_s_r": selected[item].corr(relative[item]),
                }
            )

    pd.DataFrame(summary_rows).to_csv(
        OUTPUT_ROOT / "observed_channel_correlations.csv", index=False
    )
    pd.DataFrame(item_rows).to_csv(
        OUTPUT_ROOT / "observed_channel_correlations_by_item.csv", index=False
    )


def main() -> None:
    aggregated_rows = []
    convergence_rows = []
    mrm_rows = []
    for unit in UNITS:
        for model in AGGREGATED_MODELS:
            path = OUTPUT_ROOT / unit / model / "summary.json"
            if not path.is_file():
                continue
            summary = json.loads(path.read_text(encoding="utf-8"))
            fit = summary["modelfit"]
            row = {
                "unit": unit,
                "model": model,
                "model_display": DISPLAY_NAMES[model],
                "LogLik": fit.get("LogLik"),
                "neg2LL": fit.get("-2LL", fit.get("neg2LL")),
                "AIC": fit.get("AIC"),
                "BIC": fit.get("BIC"),
                "CAIC": fit.get("CAIC"),
                "param_count": fit.get("param_count"),
                "rho_hat": summary.get("cov_est"),
                "fit_valid": fit.get("fit_valid", fit.get("converged", True)),
            }
            aggregated_rows.append(row)
            convergence_rows.append(
                {
                    "unit": unit,
                    "model": model,
                    "converged": fit.get("converged"),
                    "stop_reason": fit.get("stop_reason"),
                    "n_iter": fit.get("n_iter"),
                    "last_param_change": fit.get("last_param_change"),
                    "runtime_sec": fit.get("runtime_sec_total", fit.get("runtime_sec")),
                }
            )
        mrm_path = OUTPUT_ROOT / unit / "MRM" / "summary.json"
        if mrm_path.is_file():
            mrm = json.loads(mrm_path.read_text(encoding="utf-8"))
            mrm_rows.append({"unit": unit, **mrm})

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    aggregated = pd.DataFrame(aggregated_rows)
    if not aggregated.empty:
        for criterion in ("neg2LL", "AIC", "BIC", "CAIC"):
            aggregated[f"selected_{criterion}"] = False
            for unit, indices in aggregated.groupby("unit").groups.items():
                valid_indices = [index for index in indices if bool(aggregated.loc[index, "fit_valid"])]
                values = pd.to_numeric(aggregated.loc[valid_indices, criterion], errors="coerce")
                if values.notna().any():
                    aggregated.loc[values.idxmin(), f"selected_{criterion}"] = True
    aggregated.to_csv(OUTPUT_ROOT / "aggregated_model_fit_summary.csv", index=False)
    pd.DataFrame(convergence_rows).to_csv(OUTPUT_ROOT / "convergence_summary.csv", index=False)
    pd.DataFrame(mrm_rows).to_csv(OUTPUT_ROOT / "mrm_bayesian_summary.csv", index=False)
    pd.DataFrame(
        [
            {
                "model_group": "SCRM, SCRM-h, NRM, and SCRM interaction",
                "response_space": "aggregated (s,h) categories",
                "comparison": "-2LL, AIC, BIC, and CAIC are directly comparable",
            },
            {
                "model_group": "MRM",
                "response_space": "15 nonempty original option combinations",
                "comparison": "WAIC and LOO are reported separately; do not rank against aggregated-space IC",
            },
        ]
    ).to_csv(OUTPUT_ROOT / "comparison_notes.csv", index=False)
    summarize_observed_channels()
    print(f"wrote summaries under {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
