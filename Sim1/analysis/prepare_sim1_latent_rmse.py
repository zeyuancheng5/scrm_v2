import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW = ROOT.parents[3] / "new codes" / "scrm_linked" / "output" / "sim" / "S1" / "raw"
S2_RAW = ROOT.parents[3] / "new codes" / "scrm_linked" / "output" / "sim" / "S2" / "raw"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
PREVIEWS = ROOT / "previews"
NM_ORDER = ["4-2", "4-3", "5-2", "5-3", "5-4", "6-2", "6-3", "6-4"]
P_ORDER = [500, 1000, 3000]
N_ORDER = [10, 20, 30]
P_COLORS = {500: "#2563EB", 1000: "#D97706", 3000: "#059669"}
P_LINESTYLES = {500: (0, (1, 2)), 1000: (0, (6, 3)), 3000: "-"}
LATENT_MARKERS = {"rmse_phi": "o", "rmse_theta": "s"}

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


def collect_replication_rmse() -> pd.DataFrame:
    rows = []
    for meta_path in sorted(RAW.glob("*/N*_P*/rep*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not meta.get("ok", 0):
            continue
        rep_dir = meta_path.parent
        phi_true = np.load(rep_dir / "gamma_true.npy")
        theta_true = np.load(rep_dir / "theta_true.npy")
        phi_hat = np.load(rep_dir / "gamma_hat.npy")
        theta_hat = np.load(rep_dir / "theta_hat.npy")
        rows.append(
            {
                "nm": meta["nm"],
                "N": int(meta["N"]),
                "P": int(meta["P"]),
                "rep": int(meta["rep"]),
                "rmse_phi": float(np.sqrt(np.mean((phi_hat - phi_true) ** 2))),
                "rmse_theta": float(np.sqrt(np.mean((theta_hat - theta_true) ** 2))),
            }
        )
    return pd.DataFrame(rows)


def summarize(replication_rmse: pd.DataFrame) -> pd.DataFrame:
    summary = (
        replication_rmse.groupby(["P", "N", "nm"], as_index=False)
        .agg(
            rmse_phi=("rmse_phi", "mean"),
            rmse_theta=("rmse_theta", "mean"),
            replications=("rep", "size"),
        )
    )
    summary["nm"] = pd.Categorical(summary["nm"], NM_ORDER, ordered=True)
    return summary.sort_values(["P", "N", "nm"]).reset_index(drop=True)


def collect_sparsity_latent_rmse() -> pd.DataFrame:
    rows = []
    for meta_path in sorted(S2_RAW.glob("*/layer*/rep*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not meta.get("ok", 0):
            continue
        rep_dir = meta_path.parent
        layer = "L2" if meta["layer"] == "SCRM-h" else meta["layer"]
        phi_true = np.load(rep_dir / "gamma_true.npy")
        theta_true = np.load(rep_dir / "theta_true.npy")
        phi_hat = np.load(rep_dir / "gamma_hat.npy")
        theta_hat = np.load(rep_dir / "theta_hat.npy")
        rows.append(
            {
                "nm": meta["nm"],
                "layer": layer,
                "rep": int(meta["rep"]),
                "rmse_phi": float(np.sqrt(np.mean((phi_hat - phi_true) ** 2))),
                "rmse_theta": float(np.sqrt(np.mean((theta_hat - theta_true) ** 2))),
            }
        )
    replication = pd.DataFrame(rows)
    if len(replication) != 1600:
        raise RuntimeError(f"Expected 1600 S2 replications, found {len(replication)}")
    summary = (
        replication.groupby(["nm", "layer"], as_index=False)
        .agg(
            phi=("rmse_phi", "mean"),
            theta=("rmse_theta", "mean"),
            replications=("rep", "size"),
        )
    )
    return summary


def write_tex(summary: pd.DataFrame) -> None:
    lines = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lllrrrrrrrr}",
        r"\toprule",
        r"$P$ & $N$ & Latent Variable & $(4,2)$ & $(4,3)$ & $(5,2)$ & $(5,3)$ & $(5,4)$ & $(6,2)$ & $(6,3)$ & $(6,4)$ \\",
        r"\midrule",
    ]
    for sample_size in P_ORDER:
        first_sample_row = True
        for test_length in N_ORDER:
            condition = summary[
                summary["P"].eq(sample_size) & summary["N"].eq(test_length)
            ].set_index("nm")
            for latent, column in [(r"$\phi$", "rmse_phi"), (r"$\theta$", "rmse_theta")]:
                p_label = str(sample_size) if first_sample_row else ""
                n_label = str(test_length) if latent == r"$\phi$" else ""
                values = " & ".join(f"{condition.loc[nm, column]:.3f}".lstrip("0") for nm in NM_ORDER)
                lines.append(f"{p_label} & {n_label} & {latent} & {values} \\\\ ")
                first_sample_row = False
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    (TABLES / "baseline_latent_rmse.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_latent_rmse(summary: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 4, figsize=(11.8, 6.7), sharex=True, sharey=True)
    positions = np.arange(len(N_ORDER))

    for axis, nm in zip(axes.flat, NM_ORDER):
        subset = summary[summary["nm"].eq(nm)]
        for latent in ["rmse_phi", "rmse_theta"]:
            for sample_size in P_ORDER:
                line = subset[subset["P"].eq(sample_size)].set_index("N").reindex(N_ORDER)
                axis.plot(
                    positions,
                    line[latent],
                    color=P_COLORS[sample_size],
                    linestyle=P_LINESTYLES[sample_size],
                    marker=LATENT_MARKERS[latent],
                    markerfacecolor="none",
                    markeredgecolor=P_COLORS[sample_size],
                    markeredgewidth=1.2,
                    linewidth=1.6,
                    markersize=5.8,
                )
        axis.set_title(rf"$(n,m)=({nm.replace('-', ',')})$", fontsize=10)
        axis.set_xticks(positions, [str(value) for value in N_ORDER])
        axis.set_ylim(0.24, 0.52)
        axis.grid(axis="y", color="#D1D5DB", linewidth=0.55, alpha=0.7)
        axis.tick_params(axis="both", labelsize=9, width=0.8, length=3)
        axis.spines[["top", "right"]].set_visible(True)

    for axis in axes[-1, :]:
        axis.set_xlabel(r"Test length $N$", fontsize=10)
    for axis in axes[:, 0]:
        axis.set_ylabel("RMSE", fontsize=10)

    latent_handles = [
        plt.Line2D(
            [0],
            [0],
            color="black",
            linestyle="None",
            marker=LATENT_MARKERS[latent],
            markerfacecolor="none",
            markeredgecolor="black",
            markeredgewidth=1.2,
            markersize=6.2,
            label=label,
        )
        for latent, label in [("rmse_phi", r"$\phi$"), ("rmse_theta", r"$\theta$")]
    ]
    sample_handles = [
        plt.Line2D(
            [0],
            [0],
            color=P_COLORS[sample_size],
            linestyle=P_LINESTYLES[sample_size],
            linewidth=1.7,
            label=rf"$P={sample_size}$",
        )
        for sample_size in P_ORDER
    ]
    first_legend = figure.legend(
        latent_handles,
        [handle.get_label() for handle in latent_handles],
        title="Latent variable",
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.34, 0.006),
        handlelength=2.6,
        columnspacing=1.5,
    )
    figure.add_artist(first_legend)
    figure.legend(
        sample_handles,
        [handle.get_label() for handle in sample_handles],
        title="Sample size",
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.70, 0.006),
        handlelength=2.8,
        columnspacing=1.4,
    )
    figure.tight_layout(rect=(0, 0.085, 1, 1))
    figure.savefig(FIGURES / "baseline_latent_rmse.pdf", bbox_inches="tight")
    figure.savefig(PREVIEWS / "baseline_latent_rmse.png", dpi=220, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    replication_rmse = collect_replication_rmse()
    if len(replication_rmse) != 7200:
        raise RuntimeError(f"Expected 7200 successful replications, found {len(replication_rmse)}")
    summary = summarize(replication_rmse)
    if not summary["replications"].eq(100).all():
        raise RuntimeError("At least one S1 condition does not contain 100 replications")
    replication_rmse.to_csv(TABLES / "baseline_latent_rmse_by_rep.csv", index=False)
    summary.to_csv(TABLES / "baseline_latent_rmse.csv", index=False)
    sparsity_latent = collect_sparsity_latent_rmse()
    sparsity_latent.to_csv(TABLES / "sparsity_layer_latent_rmse.csv", index=False)
    item_sparsity = pd.read_csv(TABLES / "sparsity_layer_rmse.csv")
    item_sparsity["layer"] = item_sparsity["layer"].replace({"SCRM-h": "L2"})
    combined_sparsity = item_sparsity.merge(
        sparsity_latent[["nm", "layer", "phi", "theta"]],
        on=["nm", "layer"],
        how="left",
        validate="one_to_one",
    )
    combined_sparsity.to_csv(TABLES / "sparsity_layer_rmse_with_latent.csv", index=False)
    write_tex(summary)
    plot_latent_rmse(summary)


if __name__ == "__main__":
    main()
