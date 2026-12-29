from __future__ import annotations

import pickle
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "scrm_full_rerun_ubuntu"
RAW = ROOT / "results" / "raw" / "E"
FIT_ROOT = RAW / "model_fit_compare"
MATERIALS = ROOT / "manuscript" / "materials"
PREVIEWS = Path(__file__).resolve().parent / "previews"
WORKBOOK_DATA = Path(__file__).resolve().parent / "workbook_data"

sys.path.insert(0, str(SOURCE))

from analysis.diagnostics.scf import plot_scf_sr, scf_sr_scrm_r  # noqa: E402


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.linewidth": 1.0,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def load_fit(unit: str) -> dict:
    with (FIT_ROOT / unit / "SCRM_free" / "fit.pkl").open("rb") as stream:
        return pickle.load(stream)


def parameter_sequences(fit: dict, channel: str) -> list[np.ndarray]:
    sequences = []
    for spec, beta in zip(fit["specs"], fit["params"]):
        parameter_slice = {
            "lambda": spec.A_slice,
            "zeta": spec.R_slice,
            "tau": spec.b_slice,
        }[channel]
        sequences.append(np.asarray(beta[parameter_slice], dtype=float))
    return sequences


def plot_slopes() -> None:
    fits = {unit: load_fit(unit) for unit in ("Unit1", "Unit2")}
    figure, axes = plt.subplots(2, 3, figsize=(8.4, 5.7), sharey="col")
    columns = (
        ("lambda", r"Ordered $s$ level position", r"$\lambda_s$"),
        ("zeta", r"Ordered $r$ level position", r"$\zeta_r$"),
        ("tau", "State position", r"$\tau_u$"),
    )
    for row, unit in enumerate(("Unit1", "Unit2")):
        for column, (channel, xlabel, title) in enumerate(columns):
            axis = axes[row, column]
            sequences = parameter_sequences(fits[unit], channel)
            for sequence in sequences:
                positions = np.arange(1, len(sequence) + 1)
                axis.plot(positions, sequence, color="0.62", lw=1.15, alpha=0.85)
            max_length = max(len(sequence) for sequence in sequences)
            padded = np.full((len(sequences), max_length), np.nan)
            for index, sequence in enumerate(sequences):
                padded[index, : len(sequence)] = sequence
            mean_sequence = np.nanmean(padded, axis=0)
            axis.plot(
                np.arange(1, max_length + 1),
                mean_sequence,
                color="black",
                marker="o",
                ms=4.0,
                lw=2.1,
                label="Item mean",
            )
            axis.axhline(0.0, color="0.35", lw=0.9, ls=":")
            axis.set_xlim(0.75, max_length + 0.25)
            axis.set_xticks(range(1, max_length + 1))
            axis.set_xlabel(xlabel, fontsize=8.5)
            axis.tick_params(labelsize=8.5, direction="out", length=3)
            axis.grid(False)
            for spine in axis.spines.values():
                spine.set_linewidth(1.0)
            if row == 0:
                axis.set_title(title, fontsize=10.0)
        axes[row, 0].annotate(
            f"Test {unit.replace('Unit', 'Unit ')}",
            xy=(-0.25, 0.5),
            xycoords="axes fraction",
            rotation=90,
            ha="center",
            va="center",
            fontsize=10.5,
        )
    axes[0, 2].legend(loc="lower right", fontsize=8.0)
    figure.tight_layout(w_pad=1.35, h_pad=1.15)
    MATERIALS.mkdir(parents=True, exist_ok=True)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    figure.savefig(MATERIALS / "empirical_scrm_slopes.pdf", bbox_inches="tight")
    figure.savefig(PREVIEWS / "empirical_scrm_slopes.png", dpi=220, bbox_inches="tight")
    plt.close(figure)


def plot_scfs() -> None:
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    MATERIALS.mkdir(parents=True, exist_ok=True)
    for unit in ("Unit1", "Unit2"):
        fit = load_fit(unit)
        ss, sr, _ = scf_sr_scrm_r(
            fit["specs"],
            fit["params"],
            rho=float(fit["cov_est"]),
            K=401,
            border=(-4.0, 4.0),
            integration_nodes=601,
        )
        preview = PREVIEWS / f"empirical_scf_{unit.lower()}.png"
        plot_scf_sr(
            ss,
            sr,
            fit["specs"],
            preview,
            title=f"Test {unit.replace('Unit', 'Unit ')}",
            ncols=5,
        )
        shutil.copy2(preview.with_suffix(".pdf"), MATERIALS / f"empirical_scf_{unit.lower()}.pdf")


def plot_information() -> None:
    surface = pd.read_csv(WORKBOOK_DATA / "information_surface.csv")
    surface = surface[surface["model"].eq("SCRM")].copy()
    expected_rho = {"Unit1": 0.28887929609801316, "Unit2": 0.38613292582859116}
    for unit, rho in expected_rho.items():
        fit = load_fit(unit)
        if not np.isclose(float(fit["cov_est"]), rho, atol=1e-10):
            raise ValueError(f"{unit}: information data do not match the free-rho SCRM fit")

    kappa_levels = np.array([0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0])
    det_levels = np.array([0.0, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0])
    kappa_cmap = plt.get_cmap("magma")
    det_cmap = plt.get_cmap("cividis")
    kappa_norm = BoundaryNorm(kappa_levels, ncolors=kappa_cmap.N, clip=True)
    det_norm = BoundaryNorm(det_levels, ncolors=det_cmap.N, clip=True)
    figure = plt.figure(figsize=(10.2, 5.8), constrained_layout=True)
    grid = figure.add_gridspec(3, 4, height_ratios=(1.0, 1.0, 0.075))
    axes = np.array(
        [[figure.add_subplot(grid[row, column]) for column in range(4)] for row in range(2)]
    )
    kappa_color_axis = figure.add_subplot(grid[2, 2])
    det_color_axis = figure.add_subplot(grid[2, 3])
    colors = {"phi": "black", "theta": "0.42"}
    kappa_contours = None
    det_contours = None
    information_values = []
    standard_error_values = []

    for row, unit in enumerate(("Unit1", "Unit2")):
        data = surface[surface["unit"].eq(unit)]
        theta_zero = data[np.isclose(data["theta"], 0.0)].sort_values("phi")
        phi_zero = data[np.isclose(data["phi"], 0.0)].sort_values("theta")
        theta_zero = theta_zero[theta_zero["phi"].between(-4.0, 4.0)]
        phi_zero = phi_zero[phi_zero["theta"].between(-4.0, 4.0)]

        info_axis = axes[row, 0]
        info_axis.plot(
            theta_zero["phi"],
            theta_zero["I_phi_joint"],
            color=colors["phi"],
            lw=1.8,
            label=r"$I_{\phi,\mathrm{joint}}(\phi,0)$",
        )
        info_axis.plot(
            phi_zero["theta"],
            phi_zero["I_theta_joint"],
            color=colors["theta"],
            ls="--",
            lw=1.8,
            label=r"$I_{\theta,\mathrm{joint}}(0,\theta)$",
        )
        information_values.extend(
            [theta_zero["I_phi_joint"].to_numpy(), phi_zero["I_theta_joint"].to_numpy()]
        )
        info_axis.set_yscale("log")
        info_axis.set_xlim(-4.0, 4.0)
        info_axis.set_xlabel("Latent-variable level", fontsize=8.5)

        se_axis = axes[row, 1]
        se_axis.plot(
            theta_zero["phi"],
            theta_zero["SE_phi"],
            color=colors["phi"],
            lw=1.8,
            label=r"$\mathrm{SE}(\hat\phi\mid\theta=0)$",
        )
        se_axis.plot(
            phi_zero["theta"],
            phi_zero["SE_theta"],
            color=colors["theta"],
            ls="--",
            lw=1.8,
            label=r"$\mathrm{SE}(\hat\theta\mid\phi=0)$",
        )
        standard_error_values.extend(
            [theta_zero["SE_phi"].to_numpy(), phi_zero["SE_theta"].to_numpy()]
        )
        se_axis.set_yscale("log")
        se_axis.set_xlim(-4.0, 4.0)
        se_axis.set_xlabel("Latent-variable level", fontsize=8.5)
        se_axis.set_ylabel("Standard error", fontsize=8.5)

        phi_values = np.sort(data["phi"].unique())
        theta_values = np.sort(data["theta"].unique())
        kappa = data.pivot(index="phi", columns="theta", values="kappa_I").loc[
            phi_values, theta_values
        ]
        determinant = data.pivot(index="phi", columns="theta", values="det_I").loc[
            phi_values, theta_values
        ]
        kappa_axis = axes[row, 2]
        kappa_contours = kappa_axis.contourf(
            theta_values,
            phi_values,
            kappa.to_numpy(),
            levels=kappa_levels,
            cmap=kappa_cmap,
            norm=kappa_norm,
        )
        kappa_axis.contour(
            theta_values,
            phi_values,
            kappa.to_numpy(),
            levels=kappa_levels[1:-1],
            colors="black",
            linewidths=0.25,
            alpha=0.30,
        )
        det_axis = axes[row, 3]
        det_contours = det_axis.contourf(
            theta_values,
            phi_values,
            determinant.to_numpy(),
            levels=det_levels,
            cmap=det_cmap,
            norm=det_norm,
            extend="max",
        )
        det_axis.contour(
            theta_values,
            phi_values,
            determinant.to_numpy(),
            levels=det_levels[1:-1],
            colors="black",
            linewidths=0.25,
            alpha=0.30,
        )
        for heat_axis in (kappa_axis, det_axis):
            heat_axis.set_xlabel(r"$\theta$", fontsize=9)
            heat_axis.set_ylabel(r"$\phi$", fontsize=9)
            heat_axis.set_aspect("equal")
            heat_axis.set_xticks([-4, -2, 0, 2, 4])
            heat_axis.set_yticks([-4, -2, 0, 2, 4])

        for axis in axes[row]:
            axis.tick_params(labelsize=8, direction="out", length=3)
            for spine in axis.spines.values():
                spine.set_linewidth(0.9)
        axes[row, 0].annotate(
            f"Test {unit.replace('Unit', 'Unit ')}",
            xy=(-0.18, 0.5),
            xycoords="axes fraction",
            rotation=90,
            ha="center",
            va="center",
            fontsize=10.0,
        )

    axes[0, 0].set_title("Joint information", fontsize=10)
    axes[0, 1].set_title("Approximate standard error", fontsize=10)
    axes[0, 2].set_title(r"$\kappa_I(\phi,\theta)$", fontsize=10)
    axes[0, 3].set_title(r"$\det\mathbf{I}(\phi,\theta)$", fontsize=10)
    axes[0, 0].legend(loc="best", fontsize=7.2)
    axes[0, 1].legend(loc="best", fontsize=7.2)
    information_all = np.concatenate(information_values)
    standard_error_all = np.concatenate(standard_error_values)
    information_limits = (float(information_all.min()) * 0.85, float(information_all.max()) * 1.15)
    standard_error_limits = (
        float(standard_error_all.min()) * 0.85,
        float(standard_error_all.max()) * 1.15,
    )
    for axis in axes[:, 0]:
        axis.set_ylim(information_limits)
    for axis in axes[:, 1]:
        axis.set_ylim(standard_error_limits)
    kappa_colorbar = figure.colorbar(
        kappa_contours,
        cax=kappa_color_axis,
        orientation="horizontal",
        ticks=kappa_levels,
    )
    kappa_colorbar.ax.tick_params(labelsize=7, length=2)
    kappa_colorbar.set_label(r"$\kappa_I$", fontsize=8.5, labelpad=1)
    det_colorbar = figure.colorbar(
        det_contours,
        cax=det_color_axis,
        orientation="horizontal",
        ticks=[0, 1, 10, 50, 250, 1000],
    )
    det_colorbar.ax.tick_params(labelsize=7, length=2)
    det_colorbar.set_label(r"$\det\mathbf{I}$", fontsize=8.5, labelpad=1)
    MATERIALS.mkdir(parents=True, exist_ok=True)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    figure.savefig(MATERIALS / "empirical_scrm_information.pdf", bbox_inches="tight")
    figure.savefig(PREVIEWS / "empirical_scrm_information.png", dpi=220, bbox_inches="tight")
    plt.close(figure)


def plot_latent_channels() -> None:
    persons = pd.read_csv(WORKBOOK_DATA / "person_scores.csv")
    figure, axes = plt.subplots(2, 2, figsize=(8.4, 5.7), sharey="row")
    for column, unit in enumerate(("Unit1", "Unit2")):
        data = persons[persons["unit"].eq(unit)]
        mean_keys = pd.read_csv(RAW / "data" / unit / "item_metadata.csv")[
            "n_correct_options"
        ].mean()
        panels = (
            ("SCRM_phi", "mean_s", r"$\hat\phi$", r"Mean total selections $\bar s$"),
            ("SCRM_theta", "mean_r", r"$\hat\theta$", r"Mean relative correctness $\bar r$"),
        )
        for row, (x_name, y_name, xlabel, ylabel) in enumerate(panels):
            axis = axes[row, column]
            axis.scatter(
                data[x_name],
                data[y_name],
                s=13,
                facecolors="none",
                edgecolors="black",
                linewidths=0.45,
                alpha=0.55,
            )
            if y_name == "mean_s":
                axis.axhline(mean_keys, color="0.45", lw=1.0, ls="--")
            axis.set_xlabel(xlabel, fontsize=10)
            if column == 0:
                axis.set_ylabel(ylabel, fontsize=9.5)
            axis.tick_params(labelsize=8.5, direction="out", length=3)
            axis.grid(False)
            for spine in axis.spines.values():
                spine.set_linewidth(0.9)
        axes[0, column].set_title(f"Test {unit.replace('Unit', 'Unit ')}", fontsize=10.5)
    figure.tight_layout(w_pad=1.6, h_pad=1.0)
    MATERIALS.mkdir(parents=True, exist_ok=True)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    figure.savefig(MATERIALS / "empirical_scrm_latent_channels.pdf", bbox_inches="tight")
    figure.savefig(PREVIEWS / "empirical_scrm_latent_channels.png", dpi=220, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    plot_slopes()
    plot_scfs()
    plot_information()
    plot_latent_channels()
    print("wrote empirical slope, SCF, latent-channel, and information figures")


if __name__ == "__main__":
    main()
