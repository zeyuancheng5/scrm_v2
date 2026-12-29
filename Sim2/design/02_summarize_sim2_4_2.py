#!/usr/bin/env python
"""Compare 5 two-dimensional models on 4-2 (9 cells x 5 reps = 45 datasets):
SCRM, SCRM-h, SCRM-Linear, 2D-NRM (unrestricted), and 2D-NRM (rank-1).
No post-hoc rotation toward (s, r) is used for NRM models."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(".")
OUT_DIR = BASE_DIR / "new-results" / "Simulation_2_Channel_Strength" / "output"


def feasible_states(m: int, n: int):
    return [(s, h) for s in range(1, n + 1) for h in range(max(0, s - (n - m)), min(m, s) + 1)]


def corr(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def residualize(y: np.ndarray, control: np.ndarray) -> np.ndarray:
    X = np.column_stack([np.ones_like(control), control])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def partial_corr(x: np.ndarray, y: np.ndarray, control: np.ndarray) -> float:
    return corr(residualize(x, control), residualize(y, control))


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    py_df = pd.read_csv(OUT_DIR / "sim2_py_4-2_9cells_reps5.csv")
    py_df = py_df[py_df["model"] != "2D-NRM (unrestricted, rot)"].copy()
    py_df["model"] = py_df["model"].replace({"2D-NRM (unrestricted, raw)": "2D-NRM (unrestricted)"})

    r_df = pd.read_csv(OUT_DIR / "sim2_r_rank1_4-2_9cells_reps5.csv")

    states = np.asarray(feasible_states(2, 4), dtype=np.int64)
    base_rows = []
    for rep_dir_str in sorted(py_df["rep_dir"].unique()):
        rep_dir = Path(rep_dir_str)
        meta = json.loads((rep_dir / "meta.json").read_text(encoding="utf-8"))
        resp = np.load(rep_dir / "response_index.npy")
        phi_true = np.load(rep_dir / "gamma_true.npy")
        theta_true = np.load(rep_dir / "theta_true.npy")
        selected = states[resp]
        sbar = selected[:, :, 0].mean(axis=1)
        rbar = (2 * selected[:, :, 1] - selected[:, :, 0]).mean(axis=1)

        base = {
            "nm": str(meta["nm"]),
            "delta_s": float(meta["kappa_s"]),
            "delta_r": float(meta["kappa_r"]),
            "rep": int(meta["rep"]),
            "rep_dir": rep_dir_str,
        }
        for model_key, model_label in [("SCRM-r", "SCRM"), ("SCRM-h", "SCRM-h")]:
            mdir = rep_dir / "protocol" / model_key
            mf = json.loads((mdir / "modelfit.json").read_text(encoding="utf-8"))
            phi_hat = np.load(mdir / "gamma_hat.npy")
            theta_hat = np.load(mdir / "theta_hat.npy")
            ll = float(mf["LogLik"])
            q = int(mf["param_count"])
            P = int(meta["P"])
            base_rows.append({
                **base,
                "model": model_label,
                "converged": bool(mf["converged"]),
                "n_iter": int(mf.get("n_iter", -1)),
                "neg2LL": -2.0 * ll,
                "AIC": float(mf["AIC"]),
                "BIC": float(mf["BIC"]),
                "CAIC": -2.0 * ll + q * (float(np.log(P)) + 1.0),
                "q": q,
                "cov_est": float(mf.get("cov_est", 0.0)),
                "rmse_phi": rmse(phi_hat, phi_true),
                "rmse_theta": rmse(theta_hat, theta_true),
                "phi_phi_true": corr(phi_hat, phi_true),
                "phi_theta_true": corr(phi_hat, theta_true),
                "theta_theta_true": corr(theta_hat, theta_true),
                "theta_phi_true": corr(theta_hat, phi_true),
                "phi_s_partial": partial_corr(phi_hat, sbar, theta_hat),
                "theta_r_partial": partial_corr(theta_hat, rbar, phi_hat),
                "phi_r_partial": partial_corr(phi_hat, rbar, theta_hat),
                "theta_s_partial": partial_corr(theta_hat, sbar, phi_hat),
                "runtime_sec": np.nan,
            })

    all_df = pd.concat([pd.DataFrame(base_rows), py_df, r_df], ignore_index=True)
    all_df.to_csv(OUT_DIR / "sim2_4-2_all_models_reps5.csv", index=False)

    conv_df = all_df[all_df["converged"]].copy()
    for c in ["phi_phi_true", "phi_theta_true", "theta_theta_true", "theta_phi_true"]:
        conv_df[f"abs_{c}"] = conv_df[c].abs()

    summary = (
        conv_df.groupby(["delta_s", "delta_r", "model"], as_index=False)
        .agg(
            n_conv=("rep", "count"),
            neg2LL=("neg2LL", "mean"),
            BIC=("BIC", "mean"),
            rmse_phi=("rmse_phi", "mean"),
            rmse_theta=("rmse_theta", "mean"),
            abs_r_d1_phi=("abs_phi_phi_true", "mean"),
            abs_r_d1_theta=("abs_phi_theta_true", "mean"),
            abs_r_d2_theta=("abs_theta_theta_true", "mean"),
            abs_r_d2_phi=("abs_theta_phi_true", "mean"),
        )
    )
    summary.to_csv(OUT_DIR / "sim2_4-2_summary_reps5.csv", index=False)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 200)
    print("=== 4-2 Summary (converged fits, 9 cells x 5 reps, NO target rotation) ===")
    print(summary.round(3).to_string(index=False))

    print("\n=== Convergence Summary ===")
    print(all_df.groupby("model", as_index=False).agg(total=("rep", "count"), conv=("converged", "sum"), conv_rate=("converged", "mean")).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
