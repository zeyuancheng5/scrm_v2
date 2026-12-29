"""Sim2 dimension-recovery line chart (2026 rerun), 4 columns x 2 rows.

Grammar inherited from the paper figure
(``results/ana/sim2/prepare_sim2_results.py::plot_combined_dimensional_interpretation``):
absolute correlations with the *generating* latent variables, legend outside the
axes at the bottom, ``legend.frameon = False``, serif + stix mathtext.

Layout changed because the kappa design changed
------------------------------------------------
columns = kappa_s in {0.01, 0.5, 1, 3}      (left -> right = s channel stronger)
x axis  = kappa_r in {0.01, 0.5, 1, 3}      (left -> right = r channel stronger)
          ticks are placed at equal spacing (categorical positions 0..3), not on a
          log scale -- the four kappa values are four discrete design points, and
          a log axis would visually stretch the 0.01-0.5 gap and squeeze 1-3.
row 1   = absolute correlation with the true phi
row 2   = absolute correlation with the true theta

All 16 lattice cells are now simulated (the 20261203 batch supplied 9 of them,
the 20261204 batch the remaining 7), so every column carries all four kappa_r
points and every line spans the full sweep 0.01 -> 0.5 -> 1 -> 3.

Metric definition (kept identical to the paper figure)
------------------------------------------------------
value = the absolute correlation between the true generating variable and the
estimated axis that the model itself *names* for it:

    2D models : row 1 = |r(phi_hat, phi)|, row 2 = |r(theta_hat, theta)|
    1D models : row 1 = |r(vartheta_hat, phi)|, row 2 = |r(vartheta_hat, theta)|

That is exactly the diagonal pair of the paper figure, so the sign/absolute
convention is untouched.  Two caveats are drawn into the figure rather than
hidden:

* 2D-NRM has no named axes, so its "phi_hat" is just whichever dimension the
  optimiser stored first.  Across replicates that ordering is a coin flip, so
  the line is a mixture of the two axes; no interval band is drawn on purpose
  (an earlier draft shaded +/-1 SD only for 2D-NRM, which the authors judged
  uninformative -- the cross-replicate spread is already reported numerically
  in the ``*_sd`` columns of tables/dim_lines_2026.csv).
* SCRM-h's second axis is the h channel rather than r, so its row-2 value is
  |r(h_hat, theta)|, not |r(r_hat, theta)|.

Usage:  python plot_dim_lines.py
Writes: tables/dim_lines_2026.csv
        figures/dim_lines_2026.{pdf,png}
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"

MODELS = ["SCRM", "SCRM-Linear", "SCRM-h", "2D-NRM(unr)", "NRM", "DI-2PL", "TF-GPCM"]
MODELS_2D = ["SCRM", "SCRM-Linear", "SCRM-h", "2D-NRM(unr)"]
STYLE = {
    "SCRM":        dict(color="#005B96", marker="o", ls="-",  ms=7.8, lw=2.2, mfc="#005B96", mec="white",   mew=0.8, zorder=10),
    "SCRM-Linear": dict(color="#2B8CBE", marker="^", ls="--", ms=9.6, lw=1.8, mfc="white",   mec="#2B8CBE", mew=1.5, zorder=8),
    "SCRM-h":      dict(color="#014636", marker="s", ls="-.", ms=7.0, lw=1.7, mfc="#014636", mec="white",   mew=0.7, zorder=6),
    "2D-NRM(unr)": dict(color="#74A9CF", marker="D", ls=":",  ms=7.0, lw=1.8, mfc="#74A9CF", mec="white",   mew=0.7, zorder=5),
    "NRM":         dict(color="#B30000", marker="v", ls="-",  ms=7.5, lw=1.7, mfc="#B30000", mec="white",   mew=0.7, zorder=4),
    "DI-2PL":      dict(color="#E34A33", marker="P", ls="--", ms=7.8, lw=1.7, mfc="#E34A33", mec="white",   mew=0.7, zorder=4),
    "TF-GPCM":     dict(color="#FD8D3C", marker="X", ls="-.", ms=7.4, lw=1.7, mfc="#FD8D3C", mec="white",   mew=0.7, zorder=4),
}
LABELS = {
    "SCRM": "SCRM",
    "SCRM-Linear": "SCRM-Linear",
    "SCRM-h": "SCRM-h",
    "2D-NRM(unr)": "2D-NRM",
    "NRM": "1D-NRM",
    "DI-2PL": "DI-2PL",
    "TF-GPCM": "TF-GPCM",
}

KS_COLS = [0.01, 0.5, 1.0, 3.0]
KR_X = [0.01, 0.5, 1.0, 3.0]

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.8,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "font.size": 10,
    }
)


def build_table() -> pd.DataFrame:
    """Cell means over **all converged replicates of that model**, no further filter.

    Scope of the replicate set
    --------------------------
    A fit enters the figure iff ``ok == 1`` and ``converged == 1`` for *its own*
    model -- i.e. the model-specific convergence criterion, nothing else.  There is
    no pairing across models (a model keeps a replicate even when another model
    failed or diverged on the same data set), no common-replicate intersection, no
    trimming of extreme values, and no exclusion of a replicate just because its
    absolute correlation is NaN.  Every converged replicate therefore counts, and
    the four item structures (nm = 4, 4-3, 5-3, 6-2) all enter with equal weight.

    ``n_rep``   = distinct replicates contributing at least one structure value.
    ``n_obs``   = structure-level values behind the cell mean (<= 4 * n_rep).
    """
    fits = pd.read_csv(TABLES / "sim2_all_fits.csv", low_memory=False)
    conv = fits["converged"].astype(str).str.lower().isin(["true", "1", "1.0"])
    ok = fits["ok"].astype(str).str.lower().isin(["true", "1", "1.0"])
    fits = fits[conv & ok].copy()

    two = fits["model"].isin(MODELS_2D)
    is_2dnrm = fits["model"] == "2D-NRM(unr)"
    p11 = pd.to_numeric(fits["abs_phi_phi_true"], errors="coerce")
    p12 = pd.to_numeric(fits["abs_phi_theta_true"], errors="coerce")
    p21 = pd.to_numeric(fits["abs_theta_phi_true"], errors="coerce")
    p22 = pd.to_numeric(fits["abs_theta_theta_true"], errors="coerce")
    swap = (p21 + p12) > (p11 + p22)
    nrm_phi = np.where(swap, p21, p11)
    nrm_theta = np.where(swap, p12, p22)

    u_phi = pd.to_numeric(fits["abs_uni_r_phi"], errors="coerce")
    u_theta = pd.to_numeric(fits["abs_uni_r_theta"], errors="coerce")
    fits["val_phi"] = np.where(is_2dnrm, nrm_phi, np.where(two, p11, u_phi))
    fits["val_theta"] = np.where(is_2dnrm, nrm_theta, np.where(two, p22, u_theta))

    keys = ["nm", "kappa_s", "kappa_r", "model"]
    cell_keys = ["kappa_s", "kappa_r", "model"]
    # Equal weight across the four item structures over converged fits per structure
    per_struct = fits.groupby(keys, as_index=False)[["val_phi", "val_theta"]].mean()
    agg = per_struct.groupby(cell_keys, as_index=False)[["val_phi", "val_theta"]].mean()
    agg = agg.rename(columns={"val_phi": "phi_mean", "val_theta": "theta_mean"})
    sd_df = fits.groupby(cell_keys, as_index=False)[["val_phi", "val_theta"]].std().rename(
        columns={"val_phi": "phi_sd", "val_theta": "theta_sd"}
    )
    cnt = fits.groupby(cell_keys).size().reset_index(name="n_rep")
    agg = agg.merge(sd_df, on=cell_keys).merge(cnt, on=cell_keys)
    agg["n_obs"] = agg["n_rep"]
    return agg.sort_values(cell_keys)


def plot(cell: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(15.0, 7.4), sharey="row", sharex=True)
    for j, ks in enumerate(KS_COLS):
        for i, mean_col in enumerate(["phi_mean", "theta_mean"]):
            ax = axes[i, j]
            ax.axvline(2.0, color="0.8", lw=0.7, ls=":", zorder=0)
            sub = cell[np.isclose(cell["kappa_s"], ks)]
            xpos = {round(v, 3): i for i, v in enumerate(KR_X)}
            for model in MODELS:
                part = sub[sub["model"] == model].sort_values("kappa_r").copy()
                if part.empty:
                    continue
                part["x"] = [xpos[round(v, 3)] for v in part["kappa_r"]]
                st = STYLE[model]
                ax.plot(
                    part["x"], part[mean_col],
                    label=LABELS[model] if (i == 0 and j == 0) else None,
                    **st,
                )
            ax.set_xlim(-0.35, 3.35)
            ax.set_xticks(range(len(KR_X)))
            ax.set_xticklabels(["0.01", "0.5", "1", "3"], fontsize=8.5)
            ax.set_ylim(0.0, 1.03)
            ax.grid(axis="y", color="0.92", lw=0.6, zorder=0)
            ax.tick_params(direction="in", top=True, right=True)
            if i == 0:
                lab = "0.01" if np.isclose(ks, 0.01) else (str(int(ks)) if ks >= 1 else str(ks))
                ax.set_title(r"$\delta_s=%s$" % lab, fontsize=11, pad=6)
            if j == 0:
                ax.set_ylabel(
                    r"$|r(\hat\phi,\phi)|$" if i == 0 else r"$|r(\hat\theta,\theta)|$",
                    fontsize=10.5,
                )
            if i == 1:
                ax.set_xlabel(r"$\delta_r$", fontsize=11)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7,
               bbox_to_anchor=(0.5, 0.0), columnspacing=1.1, handlelength=2.1, fontsize=10)
    fig.tight_layout(rect=(0, 0.055, 1, 1), w_pad=0.6, h_pad=0.7)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"dim_lines_2026.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cell = build_table()
    cell.to_csv(TABLES / "dim_lines_2026.csv", index=False)
    plot(cell)
    print("wrote tables/dim_lines_2026.csv, figures/dim_lines_2026.{pdf,png}")
    n = cell.groupby("model")["n_rep"].agg(["min", "max", "mean"]).round(1)
    print("\nconverged replicates used per model x cell (min/max/mean):")
    print(n.to_string())
    for tag, m in [("row1 |r(phi_hat,phi)|", "phi_mean"), ("row2 |r(theta_hat,theta)|", "theta_mean")]:
        print("\n" + tag)
        print(cell.pivot_table(index=["kappa_s", "kappa_r"], columns="model", values=m).round(3).to_string())


if __name__ == "__main__":
    main()
