from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[2]
S2_OUT = PROJECT / "results" / "raw" / "S2"
RAW = S2_OUT / "raw"
SOURCE = ROOT / "source_data" / "S2"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
PREVIEWS = ROOT / "previews"
LAYER_ORDER = ["L0", "L1", "L2", "L3"]
NM_ORDER = ["5-4", "6-2", "6-3", "6-4"]
COLORS = {"5-4": "#2563EB", "6-2": "#D97706", "6-3": "#059669", "6-4": "#7C3AED"}

def load_recovery() -> tuple[pd.DataFrame, pd.DataFrame]:
    recovery = pd.read_csv(S2_OUT / "recovery_by_layer.csv")
    completed = recovery[recovery["rep_complete"].eq(1)].copy()
    valid = completed[completed["fit_valid"].eq(1) & completed["converged"].eq(1)].copy()
    completed["layer"] = pd.Categorical(completed["layer"], LAYER_ORDER, ordered=True)
    valid["layer"] = pd.Categorical(valid["layer"], LAYER_ORDER, ordered=True)
    return completed.sort_values(["nm", "layer", "rep"]), valid.sort_values(["nm", "layer", "rep"])


def collect_latent_rmse(valid: pd.DataFrame) -> pd.DataFrame:
    valid_keys = set(zip(valid["nm"], valid["layer"].astype(str), valid["rep"]))
    rows = []
    for meta_path in sorted(RAW.glob("*/layer*/rep*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        key = (meta["nm"], meta["layer"], int(meta["rep"]))
        if key not in valid_keys:
            continue
        rep_dir = meta_path.parent
        phi_true = np.load(rep_dir / "gamma_true.npy")
        theta_true = np.load(rep_dir / "theta_true.npy")
        phi_hat = np.load(rep_dir / "gamma_hat.npy")
        theta_hat = np.load(rep_dir / "theta_hat.npy")
        rows.append(
            {
                "nm": meta["nm"],
                "layer": meta["layer"],
                "rep": int(meta["rep"]),
                "phi_rmse": float(np.sqrt(np.mean((phi_hat - phi_true) ** 2))),
                "theta_rmse": float(np.sqrt(np.mean((theta_hat - theta_true) ** 2))),
            }
        )
    latent = pd.DataFrame(rows)
    if len(latent) != len(valid):
        raise RuntimeError(f"Expected {len(valid)} valid latent records, found {len(latent)}")
    latent["layer"] = pd.Categorical(latent["layer"], LAYER_ORDER, ordered=True)
    return latent.sort_values(["nm", "layer", "rep"]).reset_index(drop=True)


def grouped(valid: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    named = {target: (source, "mean") for target, source in columns.items()}
    out = (
        valid.groupby(["nm", "N", "P", "layer"], observed=True, as_index=False)
        .agg(**named, replications=("rep", "size"))
    )
    out["layer"] = out["layer"].astype(str)
    return out.sort_values(["nm", "layer"]).reset_index(drop=True)


def summarize(completed: pd.DataFrame, valid: pd.DataFrame, latent: pd.DataFrame) -> dict[str, pd.DataFrame]:
    item_bias = grouped(valid, {"tau": "b_bias", "lambda": "A_bias", "zeta": "R_bias"})
    item_rmse = grouped(valid, {"tau": "b_rmse", "lambda": "A_rmse", "zeta": "R_rmse"})
    item_r = grouped(valid, {"tau": "b_r", "lambda": "A_r", "zeta": "R_r"})
    latent_r = grouped(valid, {"phi_r": "r_g", "theta_r": "r_t", "empty_rate": "empty_rate"})
    latent_rmse = (
        latent.groupby(["nm", "layer"], observed=True, as_index=False)
        .agg(phi=("phi_rmse", "mean"), theta=("theta_rmse", "mean"), replications=("rep", "size"))
    )
    latent_rmse["layer"] = latent_rmse["layer"].astype(str)
    latent_rmse = latent_rmse.sort_values(["nm", "layer"]).reset_index(drop=True)
    combined = item_rmse.merge(latent_rmse, on=["nm", "layer", "replications"], validate="one_to_one")
    convergence = (
        completed.groupby(["nm", "layer"], observed=True, as_index=False)
        .agg(
            replications=("rep", "size"),
            converged=("converged", "sum"),
            convergence_rate=("converged", "mean"),
            mean_iterations=("n_iter", "mean"),
            max_iterations=("n_iter", "max"),
        )
    )
    convergence["layer"] = convergence["layer"].astype(str)
    convergence = convergence.sort_values(["nm", "layer"]).reset_index(drop=True)
    invalid = completed[completed["fit_valid"].ne(1)].copy()
    invalid["layer"] = invalid["layer"].astype(str)
    invalid = invalid[
        [
            "nm",
            "layer",
            "rep",
            "stop_reason",
            "n_iter_coarse",
            "n_iter_fine",
            "last_param_change",
            "last_nll_rate",
        ]
    ].sort_values(["nm", "layer", "rep"])
    return {
        "item_bias": item_bias,
        "item_rmse": item_rmse,
        "item_r": item_r,
        "latent_r": latent_r,
        "latent_rmse": latent_rmse,
        "rmse_with_latent": combined,
        "convergence_summary": convergence,
        "invalid_fits": invalid,
    }


def write_outputs(completed: pd.DataFrame, latent: pd.DataFrame, summaries: dict[str, pd.DataFrame]) -> None:
    SOURCE.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    completed.to_csv(SOURCE / "recovery_by_layer_by_rep.csv", index=False)
    latent.to_csv(SOURCE / "latent_rmse_by_rep.csv", index=False)
    for name, frame in summaries.items():
        frame.to_csv(SOURCE / f"{name}.csv", index=False)

    summaries["item_bias"].to_csv(TABLES / "sparsity_layer_bias.csv", index=False)
    summaries["item_rmse"].to_csv(TABLES / "sparsity_layer_rmse.csv", index=False)
    summaries["latent_rmse"].to_csv(TABLES / "sparsity_layer_latent_rmse.csv", index=False)
    summaries["rmse_with_latent"].to_csv(TABLES / "sparsity_layer_rmse_with_latent.csv", index=False)
    summaries["convergence_summary"].to_csv(TABLES / "sparsity_convergence_summary.csv", index=False)

    for stem, frame in (
        ("sparsity_layer_bias", summaries["item_bias"]),
        ("sparsity_layer_rmse", summaries["item_rmse"]),
    ):
        (TABLES / f"{stem}.tex").write_text(
            frame.to_latex(index=False, float_format=lambda value: f"{value:.3f}"),
            encoding="utf-8",
        )

    combined = summaries["rmse_with_latent"]
    combined.set_index(["nm", "layer"])[
        ["replications", "tau", "lambda", "zeta", "phi", "theta"]
    ].to_latex(
        TABLES / "sparsity_layer_rmse_multiindex.tex",
        float_format=lambda value: f"{value:.3f}",
        multirow=True,
    )
    lines = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrr}",
        r"\toprule",
        r"$(n,m)$ & Layer & $\tau$ & $\lambda$ & $\zeta$ & $\phi$ & $\theta$ \\",
        r"\midrule",
    ]
    for nm in NM_ORDER:
        subset = combined[combined["nm"].eq(nm)].set_index("layer").reindex(LAYER_ORDER)
        first = True
        for layer, row in subset.iterrows():
            nm_label = rf"$({nm.replace('-', ',')})$" if first else ""
            values = [row[column] for column in ["tau", "lambda", "zeta", "phi", "theta"]]
            value_text = " & ".join(f"{value:.3f}".lstrip("0") for value in values)
            lines.append(f"{nm_label} & ${layer}$ & {value_text} \\\\")
            first = False
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    (TABLES / "sparsity_layer_rmse_with_latent.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_layers(frame: pd.DataFrame, columns: list[tuple[str, str]], ylabel: str, output: Path) -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )
    FIGURES.mkdir(parents=True, exist_ok=True)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, len(columns), figsize=(11.2, 3.55), sharex=True)
    positions = np.arange(len(LAYER_ORDER))
    for axis, (column, label) in zip(np.atleast_1d(axes), columns):
        for nm in NM_ORDER:
            subset = frame[frame["nm"].eq(nm)].set_index("layer").reindex(LAYER_ORDER)
            axis.plot(
                positions,
                subset[column],
                marker="o",
                linewidth=1.55,
                markersize=4.2,
                color=COLORS[nm],
                label=rf"$({nm.replace('-', ',')})$",
            )
        axis.set_title(label)
        axis.set_xticks(positions, LAYER_ORDER)
        axis.set_xlabel("Sparsity layer")
        axis.grid(axis="y", color="0.88", linewidth=0.65)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.01))
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    figure.savefig(output, bbox_inches="tight")
    figure.savefig(PREVIEWS / f"{output.stem}.png", dpi=220, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    completed, valid = load_recovery()
    latent = collect_latent_rmse(valid)
    summaries = summarize(completed, valid, latent)
    write_outputs(completed, latent, summaries)
    try:
        plot_layers(
            summaries["rmse_with_latent"],
            [("tau", r"$\tau$"), ("lambda", r"$\lambda$"), ("zeta", r"$\zeta$"), ("phi", r"$\phi$"), ("theta", r"$\theta$")],
            "RMSE",
            FIGURES / "sparsity_layer_rmse.pdf",
        )
        plot_layers(
            summaries["item_bias"],
            [("tau", r"$\tau$"), ("lambda", r"$\lambda$"), ("zeta", r"$\zeta$")],
            "Bias",
            FIGURES / "sparsity_layer_bias.pdf",
        )
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        print("S2 plots retained: matplotlib is unavailable in the local analysis environment")
    print(
        f"S2 updated: completed={len(completed)} valid={len(valid)} "
        f"nonconverged={len(completed) - len(valid)}"
    )


if __name__ == "__main__":
    main()
