from pathlib import Path
import json
import shutil

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source_data"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
CHANNEL_RECOVERY_SOURCE = (
    ROOT.parents[3]
    / "new codes"
    / "scrm_linked"
    / "output"
    / "sim"
    / "S2"
    / "recovery_by_channel_empty.csv"
)

PARAMETERS = {"b": r"$\tau$", "A": r"$\lambda$", "R": r"$\zeta$"}
PARAMETER_NAMES = {"b": "tau", "A": "lambda", "R": "zeta"}
NM_ORDER = ["4-2", "4-3", "5-2", "5-3", "5-4", "6-2", "6-3", "6-4"]
LAYER_ORDER = ["L0", "L1", "L2", "L3"]
N_COLORS = {10: "#3B82F6", 20: "#111827", 30: "#D97706"}
SPARSITY_COLORS = {"5-4": "#2563EB", "6-2": "#D97706", "6-3": "#059669", "6-4": "#7C3AED"}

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


def read_sheet(study, name):
    rows = json.loads((SOURCE / study / f"{name}.json").read_text())
    return pd.DataFrame(rows[1:], columns=rows[0])


def numeric(data, columns):
    for column in columns:
        data[column] = pd.to_numeric(data[column])
    return data


def save_table(data, stem):
    data.to_csv(TABLES / f"{stem}.csv", index=False)
    (TABLES / f"{stem}.tex").write_text(
        data.to_latex(index=False, float_format=lambda value: f"{value:.3f}"),
        encoding="utf-8",
    )


baseline_rmse = numeric(read_sheet("S1", "item_rmse"), ["N", "P", "b", "A", "R", "n"])
baseline_bias = numeric(read_sheet("S1", "item_bias"), ["N", "P", "b", "A", "R", "n"])

sparse_rmse = numeric(read_sheet("S2", "item_rmse"), ["N", "P", "b", "A", "R", "n"])
sparse_bias = numeric(read_sheet("S2", "item_bias"), ["N", "P", "b", "A", "R", "n"])
sparse_rmse["layer"] = sparse_rmse["layer"].replace({"SCRM-h": "L2"})
sparse_bias["layer"] = sparse_bias["layer"].replace({"SCRM-h": "L2"})
sparse_rmse["layer"] = pd.Categorical(sparse_rmse["layer"], categories=LAYER_ORDER, ordered=True)
sparse_bias["layer"] = pd.Categorical(sparse_bias["layer"], categories=LAYER_ORDER, ordered=True)
sparse_rmse = sparse_rmse.sort_values(["nm", "layer"]).reset_index(drop=True)
sparse_bias = sparse_bias.sort_values(["nm", "layer"]).reset_index(drop=True)

channel_copy = SOURCE / "S2" / "recovery_by_channel_empty.csv"
shutil.copyfile(CHANNEL_RECOVERY_SOURCE, channel_copy)
channel_recovery = pd.read_csv(channel_copy)
channel_recovery = channel_recovery[channel_recovery["ok"] == 1].copy()
channel_parts = []
for channel_name, class_column in [("s", "ch_s"), ("r", "ch_r")]:
    part = channel_recovery[["nm", "rep", class_column, "b_rmse", "A_rmse", "R_rmse"]].copy()
    part["channel"] = channel_name
    part["level_class"] = np.where(part[class_column] == "C0", "V0", "V1")
    channel_parts.append(part)
channel_long = pd.concat(channel_parts, ignore_index=True)
sparse_v_rmse = (
    channel_long.groupby(["nm", "channel", "level_class"], observed=True)
    .agg(n=("rep", "size"), b=("b_rmse", "mean"), A=("A_rmse", "mean"), R=("R_rmse", "mean"))
    .reindex(
        pd.MultiIndex.from_product(
            [["5-4", "6-2", "6-3", "6-4"], ["s", "r"], ["V0", "V1"]],
            names=["nm", "channel", "level_class"],
        )
    )
    .reset_index()
)
sparse_v_rmse["n"] = sparse_v_rmse["n"].fillna(0).astype(int)

save_table(baseline_rmse, "baseline_rmse")
save_table(baseline_bias, "baseline_bias")
save_table(sparse_rmse, "sparsity_layer_rmse")
save_table(sparse_bias, "sparsity_layer_bias")
save_table(sparse_v_rmse, "sparsity_level_rmse")

layer_multiindex = sparse_rmse.set_index(["nm", "layer"])[["n", "b", "A", "R"]].copy()
layer_multiindex.index.names = [r"$(n,m)$", "Layer"]
layer_multiindex.columns = pd.MultiIndex.from_tuples(
    [("Replications", "$n$") , ("RMSE", r"$\tau$") , ("RMSE", r"$\lambda$") , ("RMSE", r"$\zeta$")]
)
level_multiindex = sparse_v_rmse.set_index(["nm", "channel", "level_class"])[["n", "b", "A", "R"]].copy()
level_multiindex.index.names = [r"$(n,m)$", "Missing level", "Class"]
level_multiindex.columns = pd.MultiIndex.from_tuples(
    [("Replications", "$n$") , ("RMSE", r"$\tau$") , ("RMSE", r"$\lambda$") , ("RMSE", r"$\zeta$")]
)
(TABLES / "sparsity_layer_rmse_multiindex.tex").write_text(
    layer_multiindex.to_latex(
        escape=False,
        float_format=lambda value: f"{value:.3f}",
        multirow=True,
        multicolumn=True,
        sparsify=True,
        column_format="llrrrr",
    ),
    encoding="utf-8",
)
(TABLES / "sparsity_level_rmse_multiindex.tex").write_text(
    level_multiindex.to_latex(
        escape=False,
        float_format=lambda value: f"{value:.3f}",
        na_rep="--",
        multirow=True,
        multicolumn=True,
        sparsify=True,
        column_format="lllrrrr",
    ),
    encoding="utf-8",
)


def style_axis(axis):
    axis.grid(axis="y", color="0.88", linewidth=0.65)
    axis.spines[["top", "right"]].set_visible(False)


def plot_baseline(data, metric, output):
    with PdfPages(output) as pdf:
        for parameter, label in PARAMETERS.items():
            figure, axes = plt.subplots(2, 4, figsize=(11.6, 6.4), sharex=True, sharey=True)
            for axis, nm in zip(axes.flat, NM_ORDER):
                subset = data[data["nm"] == nm]
                sample_positions = np.arange(3)
                for test_length in [10, 20, 30]:
                    line = subset[subset["N"] == test_length].sort_values("P")
                    axis.plot(
                        sample_positions,
                        line[parameter],
                        marker="o",
                        linewidth=1.45,
                        markersize=3.8,
                        color=N_COLORS[test_length],
                        label=rf"$N={test_length}$",
                    )
                axis.axhline(0, color="0.65", linewidth=0.55)
                axis.set_title(rf"$(n,m)=({nm.replace('-', ',')})$", fontsize=10)
                axis.set_xticks(sample_positions, ["500", "1000", "3000"])
                style_axis(axis)
            for axis in axes[-1, :]:
                axis.set_xlabel(r"Sample size $P$")
            for axis in axes[:, 0]:
                axis.set_ylabel(metric)
            handles, legend_labels = axes[0, 0].get_legend_handles_labels()
            figure.legend(handles, legend_labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.96))
            suffix = "" if metric == "RMSE" else " (near zero by construction)"
            figure.suptitle(f"Baseline {metric} for {label}{suffix}", fontsize=13, y=0.995)
            figure.tight_layout(rect=(0, 0, 1, 0.93))
            pdf.savefig(figure, bbox_inches="tight")
            plt.close(figure)


plot_baseline(baseline_rmse, "RMSE", FIGURES / "baseline_rmse.pdf")
plot_baseline(baseline_bias, "Bias", FIGURES / "baseline_bias.pdf")


def plot_baseline_combined(data, output):
    figure, axes = plt.subplots(2, 4, figsize=(11.8, 6.7), sharex=True, sharey=True)
    sample_positions = np.arange(3)
    test_colors = {
        10: SPARSITY_COLORS["5-4"],
        20: SPARSITY_COLORS["6-2"],
        30: SPARSITY_COLORS["6-3"],
    }
    parameter_styles = {
        "b": {"marker": "o", "offset": -0.055},
        "A": {"marker": "s", "offset": 0.000},
        "R": {"marker": "^", "offset": 0.055},
    }
    test_styles = {
        10: (0, (1, 2)),
        20: (0, (6, 3)),
        30: "-",
    }
    for axis, nm in zip(axes.flat, NM_ORDER):
        subset = data[data["nm"] == nm]
        for parameter in ["b", "A", "R"]:
            for test_length in [10, 20, 30]:
                line = subset[subset["N"] == test_length].sort_values("P")
                axis.plot(
                    sample_positions + parameter_styles[parameter]["offset"],
                    line[parameter],
                    color=test_colors[test_length],
                    linestyle=test_styles[test_length],
                    marker=parameter_styles[parameter]["marker"],
                    markerfacecolor="none",
                    markeredgecolor=test_colors[test_length],
                    markeredgewidth=1.1,
                    linewidth=1.5,
                    markersize=5.2,
                    alpha=1.0,
                )
        axis.set_title(rf"$(n,m)=({nm.replace('-', ',')})$", fontsize=10)
        axis.set_xticks(sample_positions, ["500", "1000", "3000"])
        style_axis(axis)
        axis.spines[["top", "right"]].set_visible(True)
    for axis in axes[-1, :]:
        axis.set_xlabel(r"Sample size $P$")
    for axis in axes[:, 0]:
        axis.set_ylabel("RMSE")

    parameter_handles = [
        plt.Line2D(
            [0],
            [0],
            color="black",
            linestyle="None",
            marker=parameter_styles[key]["marker"],
            markerfacecolor="none",
            markeredgecolor="black",
            markeredgewidth=1.1,
            markersize=5.8,
            label=label,
        )
        for key, label in [("b", r"$\tau$"), ("A", r"$\lambda$"), ("R", r"$\zeta$")]
    ]
    test_handles = [
        plt.Line2D(
            [0],
            [0],
            color=test_colors[test_length],
            linestyle=test_styles[test_length],
            linewidth=1.5,
            label=rf"$N={test_length}$",
        )
        for test_length in [10, 20, 30]
    ]
    first_legend = figure.legend(
        parameter_handles,
        [handle.get_label() for handle in parameter_handles],
        title="Parameter",
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.34, 0.006),
        handlelength=3.4,
        columnspacing=1.5,
    )
    figure.add_artist(first_legend)
    figure.legend(
        test_handles,
        [handle.get_label() for handle in test_handles],
        title="Test length",
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.70, 0.006),
        handlelength=2.8,
        columnspacing=1.5,
    )
    figure.tight_layout(rect=(0, 0.075, 1, 1))
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


plot_baseline_combined(baseline_rmse, FIGURES / "baseline_rmse_combined.pdf")


def plot_sparse_layers(data, metric, output):
    figure, axes = plt.subplots(1, 3, figsize=(10.8, 3.55))
    colors = SPARSITY_COLORS
    positions = np.arange(4)
    for axis, (parameter, label) in zip(axes, PARAMETERS.items()):
        for nm in ["5-4", "6-2", "6-3", "6-4"]:
            subset = data[data["nm"] == nm].set_index("layer").reindex(LAYER_ORDER)
            axis.plot(
                positions,
                subset[parameter],
                marker="o",
                linewidth=1.5,
                markersize=4,
                color=colors[nm],
                label=rf"$({nm.replace('-', ',')})$",
            )
        axis.axhline(0, color="0.65", linewidth=0.55)
        axis.set_title(label)
        axis.set_xticks(positions, LAYER_ORDER)
        axis.set_xlabel("Empty-state layer")
        style_axis(axis)
    axes[0].set_ylabel(metric)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.98))
    suffix = "" if metric == "RMSE" else " (near zero by construction)"
    figure.suptitle(f"Item-parameter {metric} across empty-state layers{suffix}", fontsize=13, y=1.05)
    figure.tight_layout(rect=(0, 0, 1, 0.90))
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def plot_sparse_levels(data, output):
    figure, axes = plt.subplots(1, 3, figsize=(10.4, 3.55))
    positions = np.arange(3)
    colors = {"s": "#2563EB", "r": "#D97706"}
    for axis, (parameter, label) in zip(axes, PARAMETERS.items()):
        for channel_name in ["s", "r"]:
            subset = data[data["channel"] == channel_name].set_index("level_class").reindex(["V0", "V1"])
            axis.plot(
                positions,
                subset[parameter],
                marker="o",
                linewidth=1.6,
                markersize=4.2,
                color=colors[channel_name],
                label=rf"Missing ${channel_name}$ level",
            )
            for x_value, y_value, count in zip(positions, subset[parameter], subset["n"]):
                horizontal_offset = -7 if channel_name == "s" else 7
                axis.annotate(
                    f"{int(count)}",
                    (x_value, y_value),
                    xytext=(horizontal_offset, 7),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color=colors[channel_name],
                )
        axis.set_title(label)
        axis.set_xticks(positions, ["V0", "V1"])
        axis.set_xlabel("Complete-level absence class")
        style_axis(axis)
    axes[0].set_ylabel("RMSE")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.98))
    figure.suptitle("Item-parameter RMSE by complete-level absence", fontsize=13, y=1.05)
    figure.text(0.5, 0.005, "Point labels give the number of replications in each class.", ha="center", fontsize=8)
    figure.tight_layout(rect=(0, 0.04, 1, 0.90))
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


summary = {
    "baseline_rmse": baseline_rmse.to_dict(orient="records"),
    "baseline_bias": baseline_bias.to_dict(orient="records"),
    "sparsity_layer_rmse": sparse_rmse.to_dict(orient="records"),
    "sparsity_layer_bias": sparse_bias.to_dict(orient="records"),
    "sparsity_level_rmse": sparse_v_rmse.to_dict(orient="records"),
}
(ROOT / "summary_tables.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

max_bias = max(
    baseline_bias[["b", "A", "R"]].abs().to_numpy().max(),
    sparse_bias[["b", "A", "R"]].abs().to_numpy().max(),
)
(ROOT / "README.md").write_text(
    "# Simulation 1 reporting candidates\n\n"
    "- `figures/baseline_rmse.pdf`: three pages for tau, lambda, and zeta across item structures, test lengths, and sample sizes.\n"
    "- `tables/sparsity_layer_rmse_multiindex.tex`: RMSE indexed by (n,m) and L0-L3.\n"
    "- `tables/sparsity_level_rmse_multiindex.tex`: RMSE indexed by (n,m), missing s/r level, and V0-V1.\n"
    "- `tables/sparsity_rmse_tables.pdf`: two-page preview of the manuscript tables.\n"
    "- Bias tables are retained for diagnosis.\n\n"
    f"The largest absolute reported signed bias is {max_bias:.3e}. Because both true and estimated parameter blocks are centered to sum to zero, pooling signed errors across a complete block makes the reported overall bias algebraically zero up to numerical precision. RMSE is therefore the informative primary recovery index; level-specific bias would require parameter-level recovery summaries rather than the existing pooled workbook summaries.\n",
    encoding="utf-8",
)
