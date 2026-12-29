"""Compare manuscript empirical SCFs (integrated over conditional normal with rho_hat)
against zero-slice curves (fixing the other latent variable at 0 = population mean)
using the exact same fitted SCRM parameters and panel layout as
manuscript/materials/empirical_scf_unit{1,2}.pdf.

Outputs are saved strictly under new-results/SCFs_rho/output/.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PKG_ROOT = ROOT / "results" / "package" / "fitting_package"
FIT_ROOT = ROOT / "results" / "raw" / "E" / "model_fit_compare"
OUT_FIGS = ROOT / "new-results" / "SCFs_rho" / "output" / "figs"
OUT_TABS = ROOT / "new-results" / "SCFs_rho" / "output" / "tables"

sys.path.insert(0, str(PKG_ROOT))
from analysis.diagnostics.scf import (  # noqa: E402
    _bottom_axes_per_column,
    _setup_mpl_academic,
    _style_axes_academic,
    scf_sr_scrm_r,
)
from estimators.scrm_r.fisher import item_probs  # noqa: E402


def load_fit(unit: str) -> dict:
    with (FIT_ROOT / unit / "SCRM_free" / "fit.pkl").open("rb") as fh:
        return pickle.load(fh)


def compute_zero_slice_sr(
    specs,
    params,
    *,
    K: int = 401,
    border: tuple[float, float] = (-4.0, 4.0),
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Compute g_s(phi, 0) = E[s | phi, theta=0] and g_r(0, theta) = E[r | phi=0, theta]."""
    grid = np.linspace(border[0], border[1], int(K))
    zeros = np.zeros_like(grid)
    ss_cols: dict[int, np.ndarray] = {}
    sr_cols: dict[int, np.ndarray] = {}
    for i, (sp, beta) in enumerate(zip(specs, params)):
        s_vals = sp.s_vals.astype(np.float64)
        r_vals = sp.r_vals.astype(np.float64)
        probs_s0 = item_probs(sp, beta, grid, zeros)
        probs_r0 = item_probs(sp, beta, zeros, grid)
        ss_cols[i + 1] = probs_s0 @ s_vals
        sr_cols[i + 1] = probs_r0 @ r_vals
    df_ss0 = pd.DataFrame(ss_cols, index=grid)
    df_sr0 = pd.DataFrame(sr_cols, index=grid)
    df_ss0.index.name = "latent"
    df_sr0.index.name = "latent"
    return df_ss0, df_sr0, grid


def plot_scf_vs_zero_slice(
    df_ss_scf: pd.DataFrame,
    df_sr_scf: pd.DataFrame,
    df_ss_zero: pd.DataFrame,
    df_sr_zero: pd.DataFrame,
    specs,
    out_png: Path,
    *,
    rho_hat: float,
    ncols: int = 5,
) -> Path:
    """Replicate empirical_scf_unit{1,2}.pdf layout with 4 curves per subplot."""
    _setup_mpl_academic()

    col_scf = "black"
    col_zero = "#C7332E"
    col_m = "0.55"

    N = len(specs)
    ncols = min(ncols, N)
    nrows = int(np.ceil(N / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(2.9 * ncols, 2.35 * nrows + 0.45),
        sharex=True,
        squeeze=False,
        gridspec_kw={"hspace": 0.32, "wspace": 0.18},
    )

    grid = df_ss_scf.index.to_numpy(dtype=float)
    y_lo = min(
        float(df_sr_scf.min().min()) - 0.2,
        float(df_sr_zero.min().min()) - 0.2,
        -0.3,
    )
    y_hi = max(
        float(df_ss_scf.max().max()) + 0.2,
        float(df_ss_zero.max().max()) + 0.2,
        max(sp.n for sp in specs) + 0.15,
    )

    for j in range(nrows * ncols):
        ax = axes[j // ncols, j % ncols]
        if j >= N:
            ax.axis("off")
            continue
        sp = specs[j]
        item = j + 1

        ss_scf = df_ss_scf[item].to_numpy(dtype=float)
        sr_scf = df_sr_scf[item].to_numpy(dtype=float)
        ss_zero = df_ss_zero[item].to_numpy(dtype=float)
        sr_zero = df_sr_zero[item].to_numpy(dtype=float)

        # Black: original SCF (integrated with rho_hat)
        ax.plot(grid, ss_scf, color=col_scf, ls="-", lw=1.45, zorder=3)
        ax.plot(grid, sr_scf, color=col_scf, ls="--", lw=1.45, zorder=3)
        # Red: fixed other latent variable = 0 (population mean)
        ax.plot(grid, ss_zero, color=col_zero, ls="-", lw=1.10, zorder=4)
        ax.plot(grid, sr_zero, color=col_zero, ls="--", lw=1.10, zorder=4)

        ax.axhline(sp.m, color=col_m, lw=0.7, ls=":", zorder=1)
        ax.axhline(0.0, color="0.75", lw=0.5, zorder=1)

        _style_axes_academic(ax)
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlim(float(grid.min()), float(grid.max()))
        ax.set_xticks([-4, -2, 0, 2, 4])
        ax.set_title(f"Item {item} ({sp.n}-{sp.m})", fontsize=9, pad=2.5)
        ax.tick_params(axis="x", labelbottom=False)
        if j % ncols == 0:
            ax.set_ylabel(r"Expected score", fontsize=8.5)

    for ax in _bottom_axes_per_column(axes, N, ncols):
        ax.tick_params(axis="x", labelbottom=True)
        ax.set_xlabel(r"$\phi$  (for $s$)  /  $\theta$  (for $r$)", fontsize=8.5)

    handles = [
        Line2D(
            [0], [0], color=col_scf, ls="-", lw=1.45,
            label=rf"SCF $S_s(\phi)=\mathrm{{E}}[s\mid\phi]$ ($\hat\rho={rho_hat:.3f}$)",
        ),
        Line2D(
            [0], [0], color=col_scf, ls="--", lw=1.45,
            label=rf"SCF $S_r(\theta)=\mathrm{{E}}[r\mid\theta]$ ($\hat\rho={rho_hat:.3f}$)",
        ),
        Line2D(
            [0], [0], color=col_m, ls=":", lw=0.9,
            label=r"$m$ (number of keys)",
        ),
        Line2D(
            [0], [0], color=col_zero, ls="-", lw=1.2,
            label=r"Fixed zero $g_s(\phi,0)=\mathrm{E}[s\mid\phi,\theta=0]$",
        ),
        Line2D(
            [0], [0], color=col_zero, ls="--", lw=1.2,
            label=r"Fixed zero $g_r(0,\theta)=\mathrm{E}[r\mid\phi=0,\theta]$",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.005),
        columnspacing=1.5,
        handlelength=2.5,
    )
    fig.subplots_adjust(bottom=0.22 if nrows <= 2 else 0.145, top=0.98)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_png


def summarize_differences(
    unit: str,
    rho_hat: float,
    specs,
    grid: np.ndarray,
    df_ss_scf: pd.DataFrame,
    df_sr_scf: pd.DataFrame,
    df_ss_zero: pd.DataFrame,
    df_sr_zero: pd.DataFrame,
) -> list[dict]:
    rows = []
    for j, sp in enumerate(specs):
        item = j + 1
        ss_s = df_ss_scf[item].to_numpy(dtype=float)
        ss_z = df_ss_zero[item].to_numpy(dtype=float)
        sr_s = df_sr_scf[item].to_numpy(dtype=float)
        sr_z = df_sr_zero[item].to_numpy(dtype=float)

        diff_s = ss_s - ss_z
        diff_r = sr_s - sr_z
        idx_s = int(np.argmax(np.abs(diff_s)))
        idx_r = int(np.argmax(np.abs(diff_r)))

        span_ss_scf = float(ss_s.max() - ss_s.min())
        span_ss_zero = float(ss_z.max() - ss_z.min())
        span_sr_scf = float(sr_s.max() - sr_s.min())
        span_sr_zero = float(sr_z.max() - sr_z.min())

        rows.append({
            "unit": unit,
            "item": item,
            "n": sp.n,
            "m": sp.m,
            "rho_hat": rho_hat,
            "ss_scf_span": span_ss_scf,
            "ss_zero_span": span_ss_zero,
            "ss_span_ratio_scf_over_zero": span_ss_scf / span_ss_zero if span_ss_zero > 1e-12 else np.nan,
            "ss_rms_diff": float(np.sqrt(np.mean(diff_s ** 2))),
            "ss_max_abs_diff": float(np.abs(diff_s[idx_s])),
            "ss_max_diff_phi": float(grid[idx_s]),
            "ss_shape_corr": float(np.corrcoef(ss_s, ss_z)[0, 1]),
            "sr_scf_span": span_sr_scf,
            "sr_zero_span": span_sr_zero,
            "sr_span_ratio_scf_over_zero": span_sr_scf / span_sr_zero if span_sr_zero > 1e-12 else np.nan,
            "sr_rms_diff": float(np.sqrt(np.mean(diff_r ** 2))),
            "sr_max_abs_diff": float(np.abs(diff_r[idx_r])),
            "sr_max_diff_theta": float(grid[idx_r]),
            "sr_shape_corr": float(np.corrcoef(sr_s, sr_z)[0, 1]),
        })
    return rows


def main() -> None:
    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    OUT_TABS.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for unit in ("Unit1", "Unit2"):
        fit = load_fit(unit)
        rho_hat = float(fit["cov_est"])
        df_ss_scf, df_sr_scf, grid = scf_sr_scrm_r(
            fit["specs"],
            fit["params"],
            rho=rho_hat,
            K=401,
            border=(-4.0, 4.0),
            integration_nodes=601,
        )
        df_ss_zero, df_sr_zero, _ = compute_zero_slice_sr(
            fit["specs"],
            fit["params"],
            K=401,
            border=(-4.0, 4.0),
        )
        out_png = OUT_FIGS / f"empirical_scf_vs_zero_slice_{unit.lower()}.png"
        plot_scf_vs_zero_slice(
            df_ss_scf,
            df_sr_scf,
            df_ss_zero,
            df_sr_zero,
            fit["specs"],
            out_png,
            rho_hat=rho_hat,
            ncols=5,
        )
        rows = summarize_differences(
            unit,
            rho_hat,
            fit["specs"],
            grid,
            df_ss_scf,
            df_sr_scf,
            df_ss_zero,
            df_sr_zero,
        )
        all_rows.extend(rows)

    df_summary = pd.DataFrame(all_rows)
    df_summary.to_csv(OUT_TABS / "scf_vs_zero_slice_comparison.csv", index=False)

    for unit in ("Unit1", "Unit2"):
        sub = df_summary[df_summary["unit"] == unit]
        print(f"=== {unit} (rho_hat={sub['rho_hat'].iloc[0]:.6f}, items={len(sub)}) ===")
        print(
            f"  S_s vs g_s(phi,0): rms_diff=[{sub['ss_rms_diff'].min():.4f}, {sub['ss_rms_diff'].max():.4f}], "
            f"max_abs=[{sub['ss_max_abs_diff'].min():.4f}, {sub['ss_max_abs_diff'].max():.4f}], "
            f"span_ratio=[{sub['ss_span_ratio_scf_over_zero'].min():.4f}, {sub['ss_span_ratio_scf_over_zero'].max():.4f}], "
            f"shape_corr_min={sub['ss_shape_corr'].min():.4f}"
        )
        print(
            f"  S_r vs g_r(0,theta): rms_diff=[{sub['sr_rms_diff'].min():.4f}, {sub['sr_rms_diff'].max():.4f}], "
            f"max_abs=[{sub['sr_max_abs_diff'].min():.4f}, {sub['sr_max_abs_diff'].max():.4f}], "
            f"span_ratio=[{sub['sr_span_ratio_scf_over_zero'].min():.4f}, {sub['sr_span_ratio_scf_over_zero'].max():.4f}], "
            f"shape_corr_min={sub['sr_shape_corr'].min():.4f}"
        )


if __name__ == "__main__":
    main()
