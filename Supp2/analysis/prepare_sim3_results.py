from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
WORKBOOK = ROOT.parents[1] / "workbooks" / "S6" / "S6.xlsx"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
PREVIEWS = ROOT / "previews"

NM_ORDER = ["4-2", "4-3", "5-3", "6-2"]
MODEL_ORDER = [r"$M_0$: fixed $\rho=0$", r"$M_1$: free $\rho$"]
MODEL_STYLES = {
    "M0": {"color": "#2563EB", "marker": "o", "linestyle": "-"},
    "M1": {"color": "#D97706", "marker": "s", "linestyle": (0, (5, 2.5))},
}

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


def tex_number(value: float) -> str:
    if abs(value) < 0.0005:
        return ".000"
    text = f"{value:.3f}"
    if text.startswith("0."):
        return text[1:]
    if text.startswith("-0."):
        return "-." + text.split(".", 1)[1]
    return text


def build_rho_recovery(fit: pd.DataFrame) -> pd.DataFrame:
    free = fit[fit["fit_setting"].eq("M1")].copy()
    rows = []
    for (rho_true, nm), group in free.groupby(["rho_true", "nm"], sort=False):
        errors = group["rho_hat"] - rho_true
        rows.append(
            {
                "rho_true": rho_true,
                "nm": nm,
                "mean_rho_hat": group["rho_hat"].mean(),
                "bias": errors.mean(),
                "rmse": np.sqrt(np.mean(errors**2)),
            }
        )
    result = pd.DataFrame(rows)
    result["nm"] = pd.Categorical(result["nm"], NM_ORDER, ordered=True)
    return result.sort_values(["rho_true", "nm"]).reset_index(drop=True)


def build_selection_table(nested: pd.DataFrame, fit: pd.DataFrame) -> pd.DataFrame:
    caic = fit.copy()
    caic["CAIC"] = caic["neg2LL"] + caic["param_count"] * (np.log(1000) + 1)
    caic = (
        caic.pivot(
            index=["nm", "rho_true", "rep"], columns="fit_setting", values="CAIC"
        )
        .reset_index()
    )
    caic["prefer_M1_caic"] = caic["M1"] < caic["M0"]
    rows = []
    for nm in NM_ORDER:
        rho0 = nested[nested["nm"].eq(nm) & nested["rho_true"].eq(0.0)]
        rho03 = nested[nested["nm"].eq(nm) & nested["rho_true"].eq(0.3)]
        caic0 = caic[caic["nm"].eq(nm) & caic["rho_true"].eq(0.0)]
        caic03 = caic[caic["nm"].eq(nm) & caic["rho_true"].eq(0.3)]
        row = {
            "nm": nm,
            "rho0_converged": len(rho0),
            "rho0_LRT": int((rho0["reject_05"] == 0).sum()),
            "rho0_AIC": int((rho0["prefer_M1_aic"] == 0).sum()),
            "rho0_BIC": int((rho0["prefer_M1_bic"] == 0).sum()),
            "rho0_CAIC": int((caic0["prefer_M1_caic"] == 0).sum()),
            "rho03_converged": len(rho03),
            "rho03_LRT": int((rho03["reject_05"] == 1).sum()),
            "rho03_AIC": int((rho03["prefer_M1_aic"] == 1).sum()),
            "rho03_BIC": int((rho03["prefer_M1_bic"] == 1).sum()),
            "rho03_CAIC": int((caic03["prefer_M1_caic"] == 1).sum()),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def build_convergence_summary(convergence: pd.DataFrame) -> pd.DataFrame:
    return (
        convergence.groupby(["nm", "rho_true"], as_index=False)
        .agg(
            replications=("rep", "size"),
            analyzed_replications=("nested_lrt_valid", "sum"),
            M0_converged=("M0_converged", "sum"),
            M1_converged=("M1_converged", "sum"),
        )
        .sort_values(["rho_true", "nm"])
        .reset_index(drop=True)
    )


def build_specification_rmse(fit: pd.DataFrame, latent: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rho_true in [0.0, 0.3]:
        for fit_setting in ["M0", "M1"]:
            item_part = fit[
                fit["rho_true"].eq(rho_true) & fit["fit_setting"].eq(fit_setting)
            ].copy()
            latent_part = latent[
                latent["rho_true"].eq(rho_true) & latent["fit_setting"].eq(fit_setting)
            ].copy()
            for nm in NM_ORDER:
                item_group = item_part[item_part["nm"].eq(nm)]
                latent_group = latent_part[latent_part["nm"].eq(nm)]
                metrics = {
                    "tau": item_group["b_rmse"].mean(),
                    "lambda": item_group["A_rmse"].mean(),
                    "zeta": item_group["R_rmse"].mean(),
                    "phi": latent_group["rmse_g"].mean(),
                    "theta": latent_group["rmse_t"].mean(),
                }
                for parameter, rmse in metrics.items():
                    rows.append(
                        {
                            "rho_true": rho_true,
                            "fit_setting": fit_setting,
                            "nm": nm,
                            "parameter": parameter,
                            "rmse": rmse,
                        }
                    )
    return pd.DataFrame(rows)


def write_tables(
    rho: pd.DataFrame,
    selection: pd.DataFrame,
    convergence: pd.DataFrame,
) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    rho.to_csv(TABLES / "rho_recovery.csv", index=False)
    selection.to_csv(TABLES / "model_selection_frequencies.csv", index=False)
    convergence.to_csv(TABLES / "convergence_summary.csv", index=False)

    rho_lines = [
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"True $\rho$ & $(n,m)$ & Mean $\hat\rho$ & Bias & RMSE \\",
        r"\midrule",
    ]
    for rho_true, group in rho.groupby("rho_true", sort=True):
        first = True
        for row in group.itertuples(index=False):
            true_label = ("0" if rho_true == 0 else ".3") if first else ""
            nm_label = f"$({str(row.nm).replace('-', ',')})$"
            rho_lines.append(
                f"{true_label} & {nm_label} & {tex_number(row.mean_rho_hat)} & "
                f"{tex_number(row.bias)} & {tex_number(row.rmse)} \\\\"
            )
            first = False
    rho_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TABLES / "rho_recovery.tex").write_text("\n".join(rho_lines) + "\n", encoding="utf-8")

    selection_lines = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrrr}",
        r"\toprule",
        r"& \multicolumn{5}{c}{True $\rho=0$: select $M_0$} & \multicolumn{5}{c}{True $\rho=.3$: select $M_1$} \\",
        r"\cmidrule(lr){2-6} \cmidrule(lr){7-11}",
        r"$(n,m)$ & $n_{\mathrm{comp}}$ & LRT & AIC & BIC & CAIC & $n_{\mathrm{comp}}$ & LRT & AIC & BIC & CAIC \\",
        r"\midrule",
    ]
    for row in selection.itertuples(index=False):
        nm_label = f"$({str(row.nm).replace('-', ',')})$"
        selection_lines.append(
            f"{nm_label} & {row.rho0_converged} & {row.rho0_LRT} & {row.rho0_AIC} & {row.rho0_BIC} & {row.rho0_CAIC} & "
            f"{row.rho03_converged} & {row.rho03_LRT} & {row.rho03_AIC} & {row.rho03_BIC} & {row.rho03_CAIC} \\\\"
        )
    selection_lines.extend([r"\bottomrule", r"\end{tabular*}"])
    (TABLES / "model_selection_frequencies.tex").write_text(
        "\n".join(selection_lines) + "\n", encoding="utf-8"
    )


def style_axis(axis: plt.Axes) -> None:
    axis.grid(axis="y", color="#D1D5DB", linewidth=0.55, alpha=0.7)
    axis.tick_params(axis="both", labelsize=9.5, width=0.8, length=3.5)
    axis.spines[["top", "right"]].set_visible(True)


def plot_specification_rmse(data: pd.DataFrame) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    parameters = ["tau", "lambda", "zeta", "phi", "theta"]
    titles = {
        "tau": r"$\tau$",
        "lambda": r"$\lambda$",
        "zeta": r"$\zeta$",
        "phi": r"$\phi$",
        "theta": r"$\theta$",
    }
    figure, axes = plt.subplots(2, 5, figsize=(11.8, 6.7), sharex=True, sharey="col")
    positions = np.arange(len(NM_ORDER))

    for row, rho_true in enumerate([0.0, 0.3]):
        for column, parameter in enumerate(parameters):
            axis = axes[row, column]
            subset = data[
                data["rho_true"].eq(rho_true) & data["parameter"].eq(parameter)
            ]
            for fit_setting in ["M0", "M1"]:
                line = (
                    subset[subset["fit_setting"].eq(fit_setting)]
                    .set_index("nm")
                    .reindex(NM_ORDER)
                )
                style = MODEL_STYLES[fit_setting]
                axis.plot(
                    positions,
                    line["rmse"],
                    color=style["color"],
                    marker=style["marker"],
                    markerfacecolor="white",
                    markeredgecolor=style["color"],
                    markeredgewidth=1.25,
                    markersize=6.4,
                    linewidth=1.9,
                    linestyle=style["linestyle"],
                    label=MODEL_ORDER[0 if fit_setting == "M0" else 1],
                )
            axis.set_xticks(positions, [value.replace("-", ",") for value in NM_ORDER], rotation=0)
            style_axis(axis)
            if row == 0:
                axis.set_title(titles[parameter], fontsize=13, pad=6)
            if row == 1:
                axis.set_xlabel(r"$(n,m)$", fontsize=11)

    for axis in axes[:, :3].flat:
        axis.set_ylim(0.10, 0.45)
    for axis in axes[:, 3:].flat:
        axis.set_ylim(0.26, 0.40)

    axes[0, 0].set_ylabel("True $\\rho=0$\nRMSE", fontsize=12)
    axes[1, 0].set_ylabel("True $\\rho=.3$\nRMSE", fontsize=12)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.026),
        fontsize=11.5,
        handlelength=3.2,
        columnspacing=2.5,
    )
    figure.tight_layout(rect=(0.015, 0.072, 0.995, 0.99), w_pad=0.75, h_pad=1.1)
    figure.savefig(FIGURES / "misspecified_correlation_recovery.pdf", bbox_inches="tight")
    figure.savefig(
        PREVIEWS / "misspecified_correlation_recovery.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(figure)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    fit = pd.read_excel(WORKBOOK, sheet_name="fit_by_rep")
    nested = pd.read_excel(WORKBOOK, sheet_name="nested_lrt_by_rep")
    latent = pd.read_excel(WORKBOOK, sheet_name="latent_abs_by_rep")
    convergence_by_rep = pd.read_excel(WORKBOOK, sheet_name="convergence_by_rep")

    rho = build_rho_recovery(fit)
    selection = build_selection_table(nested, fit)
    convergence = build_convergence_summary(convergence_by_rep)
    specification_rmse = build_specification_rmse(fit, latent)
    specification_rmse.to_csv(TABLES / "misspecified_correlation_recovery.csv", index=False)
    write_tables(rho, selection, convergence)
    plot_specification_rmse(specification_rmse)


if __name__ == "__main__":
    main()
