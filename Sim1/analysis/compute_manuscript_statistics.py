from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[2]
PACKAGE = PROJECT / "scrm_full_rerun_ubuntu"
SOURCE = ROOT / "source_data"

sys.path.insert(0, str(PACKAGE))

from estimators.scrm_r.data import state_builder  # noqa: E402
from estimators.scrm_r.models_ar import SCRM_rSpec  # noqa: E402


def valid_recovery(study: str, filename: str) -> pd.DataFrame:
    frame = pd.read_csv(SOURCE / study / filename)
    return frame[frame["fit_valid"].eq(1) & frame["converged"].eq(1)].copy()


def collect_s1_latent_bias(valid: pd.DataFrame) -> pd.DataFrame:
    valid_keys = set(zip(valid["nm"], valid["N"], valid["P"], valid["rep"]))
    rows = []
    raw = PROJECT / "results" / "raw" / "S1" / "raw"
    for meta_path in sorted(raw.glob("*/*/rep*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        key = (meta["nm"], int(meta["N"]), int(meta["P"]), int(meta["rep"]))
        if key not in valid_keys:
            continue
        rep_dir = meta_path.parent
        rows.append(
            {
                "nm": key[0],
                "N": key[1],
                "P": key[2],
                "rep": key[3],
                "phi_bias": float(np.mean(np.load(rep_dir / "gamma_hat.npy") - np.load(rep_dir / "gamma_true.npy"))),
                "theta_bias": float(np.mean(np.load(rep_dir / "theta_hat.npy") - np.load(rep_dir / "theta_true.npy"))),
            }
        )
    result = pd.DataFrame(rows)
    if len(result) != len(valid):
        raise RuntimeError(f"S1 latent bias: expected {len(valid)} records, found {len(result)}")
    return result.sort_values(["nm", "N", "P", "rep"]).reset_index(drop=True)


def s1_statistics() -> dict:
    completed = pd.read_csv(SOURCE / "S1" / "recovery_by_rep.csv")
    valid = completed[completed["fit_valid"].eq(1) & completed["converged"].eq(1)].copy()
    latent_bias = collect_s1_latent_bias(valid)
    latent_bias.to_csv(SOURCE / "S1" / "latent_bias_by_rep.csv", index=False)
    condition_bias = (
        latent_bias.groupby(["nm", "N", "P"], as_index=False)
        .agg(phi=("phi_bias", "mean"), theta=("theta_bias", "mean"), replications=("rep", "size"))
    )
    condition_bias.to_csv(SOURCE / "S1" / "latent_bias.csv", index=False)

    item_by_p = valid.groupby("P")[["b_rmse", "A_rmse", "R_rmse"]].mean()
    item_by_n = valid.groupby("N")[["b_rmse", "A_rmse", "R_rmse"]].mean()
    item_by_options = valid.assign(options=valid["n"]).groupby("options")[["b_rmse", "A_rmse", "R_rmse"]].mean()
    empty_by_n = completed.assign(any_empty=completed["empty_rate"].gt(0)).groupby("N")["any_empty"].mean()
    empty_conditional = (
        valid.assign(any_empty=valid["empty_rate"].gt(0))
        .groupby(["N", "any_empty"])[["b_rmse", "A_rmse", "R_rmse"]]
        .mean()
    )
    latent_by_n = pd.read_csv(SOURCE / "S1" / "latent_rmse_by_rep.csv").groupby("N")[["phi_rmse", "theta_rmse"]].mean()
    latent_by_options = (
        pd.read_csv(SOURCE / "S1" / "latent_rmse_by_rep.csv")
        .assign(options=lambda frame: frame["nm"].str.split("-").str[0].astype(int))
        .groupby("options")[["phi_rmse", "theta_rmse"]]
        .mean()
    )

    return {
        "completed": int(len(completed)),
        "valid": int(len(valid)),
        "convergence_rate": float(len(valid) / len(completed)),
        "max_abs_item_condition_bias": float(
            pd.read_csv(SOURCE / "S1" / "item_bias.csv")[["tau", "lambda", "zeta"]].abs().to_numpy().max()
        ),
        "max_abs_latent_condition_bias": float(condition_bias[["phi", "theta"]].abs().to_numpy().max()),
        "item_rmse_by_P": item_by_p.to_dict(orient="index"),
        "item_rmse_by_N": item_by_n.to_dict(orient="index"),
        "item_rmse_by_options": item_by_options.to_dict(orient="index"),
        "any_empty_rate_by_N": empty_by_n.to_dict(),
        "item_rmse_by_N_and_any_empty": {
            f"{n}_{int(any_empty)}": row.to_dict() for (n, any_empty), row in empty_conditional.iterrows()
        },
        "latent_rmse_by_N": latent_by_n.to_dict(orient="index"),
        "latent_rmse_by_options": latent_by_options.to_dict(orient="index"),
    }


def s2_level_analysis(valid: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid_keys = set(zip(valid["nm"], valid["layer"].astype(str), valid["rep"]))
    raw = PROJECT / "results" / "raw" / "S2" / "raw"
    rep_rows = []
    level_rows = []
    for meta_path in sorted(raw.glob("*/layer*/rep*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        key = (meta["nm"], meta["layer"], int(meta["rep"]))
        if key not in valid_keys:
            continue
        rep_dir = meta_path.parent
        response = np.load(rep_dir / "response_index.npy")
        states = state_builder(int(meta["m"]), int(meta["n"]))
        spec = SCRM_rSpec(int(meta["m"]), int(meta["n"]), states)
        s_affected = 0
        r_affected = 0
        for item in range(int(meta["N"])):
            observed_states = np.unique(response[:, item])
            observed_s = set(spec.s_vals[observed_states].tolist())
            observed_r_indices = set(spec.r_index[observed_states].tolist())
            missing_s = set(range(spec.n_a)) - {value - 1 for value in observed_s}
            missing_r = set(range(spec.n_r)) - observed_r_indices
            s_affected += bool(missing_s)
            r_affected += bool(missing_r)
            true = np.load(rep_dir / f"param_true_{item}.npy")
            estimated = np.load(rep_dir / f"param_hat_{item}.npy")
            for channel, parameter_slice, missing in (
                ("s", spec.A_slice, missing_s),
                ("r", spec.R_slice, missing_r),
            ):
                errors = (estimated[parameter_slice] - true[parameter_slice]) ** 2
                for index, squared_error in enumerate(errors):
                    level_rows.append(
                        {
                            "nm": key[0],
                            "layer": key[1],
                            "rep": key[2],
                            "item": item,
                            "channel": channel,
                            "level_index": index,
                            "observed": int(index not in missing),
                            "squared_error": float(squared_error),
                        }
                    )
        rep_rows.append(
            {
                "nm": key[0],
                "layer": key[1],
                "rep": key[2],
                "s_affected_items": s_affected,
                "r_affected_items": r_affected,
                "s_V1": int(s_affected > 0),
                "r_V1": int(r_affected > 0),
            }
        )
    reps = pd.DataFrame(rep_rows).sort_values(["nm", "layer", "rep"]).reset_index(drop=True)
    levels = pd.DataFrame(level_rows).sort_values(["nm", "layer", "rep", "item", "channel", "level_index"])
    if len(reps) != len(valid):
        raise RuntimeError(f"S2 level analysis: expected {len(valid)} records, found {len(reps)}")
    return reps, levels.reset_index(drop=True)


def s2_statistics() -> dict:
    completed = pd.read_csv(SOURCE / "S2" / "recovery_by_layer_by_rep.csv")
    valid = completed[completed["fit_valid"].eq(1) & completed["converged"].eq(1)].copy()
    reps, levels = s2_level_analysis(valid)
    reps.to_csv(SOURCE / "S2" / "channel_level_missingness_by_rep.csv", index=False)
    levels.to_csv(SOURCE / "S2" / "channel_level_squared_errors.csv", index=False)
    affected_item = levels.groupby(["nm", "layer", "rep", "item", "channel"])["observed"].transform("min").eq(0)
    level_rmse = (
        levels[affected_item].groupby(["channel", "observed"], as_index=False)
        .agg(levels=("squared_error", "size"), rmse=("squared_error", lambda values: float(np.sqrt(values.mean()))))
    )
    level_rmse.to_csv(SOURCE / "S2" / "channel_level_rmse.csv", index=False)
    combined = pd.read_csv(SOURCE / "S2" / "rmse_with_latent.csv")
    layer_means = combined.groupby("layer")[["tau", "lambda", "zeta", "phi", "theta"]].mean()
    return {
        "completed": int(len(completed)),
        "valid": int(len(valid)),
        "convergence_rate": float(len(valid) / len(completed)),
        "layer_mean_rmse": layer_means.to_dict(orient="index"),
        "V1_rate": {"s": float(reps["s_V1"].mean()), "r": float(reps["r_V1"].mean())},
        "level_rmse": {
            f"{row.channel}_{'observed' if row.observed else 'unobserved'}": float(row.rmse)
            for row in level_rmse.itertuples()
        },
    }


def main() -> None:
    output = {"S1": s1_statistics(), "S2": s2_statistics()}
    path = SOURCE / "manuscript_statistics.json"
    path.write_text(json.dumps(output, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
