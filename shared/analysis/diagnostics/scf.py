"""Subcategory Characteristic Functions for SCRM-r: S_s(γ) and S_r(θ).

Follows the SCRM SCF construction (conditional normal integration), but targets
the two SCRM-r channels:
  - S_s(γ) = E[s | γ]  (integrate θ | γ)
  - S_r(θ) = E[r | θ]  (integrate γ | θ),  r = 2h − s
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import roots_hermitenorm

from estimators.scrm_r.fisher import item_probs
from estimators.scrm_r.models_ar import SCRM_rSpec, make_scrm_r_specs
from paths import OUT_EMP, ensure_out_dirs


def scf_sr_scrm_r(
    specs: Sequence[SCRM_rSpec],
    params: Sequence[np.ndarray],
    *,
    rho: float = 0.0,
    K: int = 401,
    border: Tuple[float, float] = (-4.0, 4.0),
    integration_nodes: int = 601,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """
    Returns
    -------
    df_ss : DataFrame (index=latent grid, columns=item) — S_s(γ)
    df_sr : DataFrame (index=latent grid, columns=item) — S_r(θ)
    grid  : 1D latent grid used for both axes
    """
    rho = float(np.clip(rho, -0.99, 0.99))
    grid = np.linspace(border[0], border[1], int(K))
    sigma = np.sqrt(max(1.0 - rho**2, 1e-12))
    nodes, weights = roots_hermitenorm(int(integration_nodes))
    conditional_offsets = sigma * nodes
    normal_weights = weights / np.sqrt(2.0 * np.pi)

    phi_outer = np.repeat(grid[:, None], len(nodes), axis=1)
    theta_given_phi = rho * phi_outer + conditional_offsets[None, :]
    theta_outer = np.repeat(grid[:, None], len(nodes), axis=1)
    phi_given_theta = rho * theta_outer + conditional_offsets[None, :]

    ss_cols: Dict[int, np.ndarray] = {}
    sr_cols: Dict[int, np.ndarray] = {}
    for i, (sp, beta) in enumerate(zip(specs, params)):
        s_vals = sp.s_vals.astype(np.float64)
        r_vals = sp.r_vals.astype(np.float64)
        probs_s = item_probs(sp, beta, phi_outer.ravel(), theta_given_phi.ravel())
        expected_s = (probs_s @ s_vals).reshape(len(grid), len(nodes))
        Ss = expected_s @ normal_weights
        probs_r = item_probs(sp, beta, phi_given_theta.ravel(), theta_outer.ravel())
        expected_r = (probs_r @ r_vals).reshape(len(grid), len(nodes))
        Sr = expected_r @ normal_weights
        ss_cols[i + 1] = Ss
        sr_cols[i + 1] = Sr

    df_ss = pd.DataFrame(ss_cols, index=grid)
    df_sr = pd.DataFrame(sr_cols, index=grid)
    df_ss.index.name = "latent"
    df_sr.index.name = "latent"
    return df_ss, df_sr, grid


def channel_tables(
    specs: Sequence[SCRM_rSpec],
    params: Sequence[np.ndarray],
    unit: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    r"""Long tables of lambda_s, zeta_r, tau_u per item."""
    a_rows: list[dict] = []
    r_rows: list[dict] = []
    tau_rows: list[dict] = []
    for i, (sp, beta) in enumerate(zip(specs, params)):
        lam = np.asarray(beta[sp.A_slice], dtype=np.float64)
        zet = np.asarray(beta[sp.R_slice], dtype=np.float64)
        tau = np.asarray(beta[sp.b_slice], dtype=np.float64)
        for s, val in zip(range(1, sp.n + 1), lam):
            a_rows.append(
                {
                    "unit": unit,
                    "item": i + 1,
                    "m": sp.m,
                    "n": sp.n,
                    "s": s,
                    "lambda_s": float(val),
                }
            )
        for rv, val in zip(sp.r_levels, zet):
            r_rows.append(
                {
                    "unit": unit,
                    "item": i + 1,
                    "m": sp.m,
                    "n": sp.n,
                    "r": int(rv),
                    "zeta_r": float(val),
                }
            )
        for u_idx, ((s, h), val) in enumerate(zip(sp.states, tau)):
            tau_rows.append(
                {
                    "unit": unit,
                    "item": i + 1,
                    "m": sp.m,
                    "n": sp.n,
                    "u": u_idx + 1,
                    "s": int(s),
                    "h": int(h),
                    "r": int(2 * h - s),
                    "tau_u": float(val),
                }
            )
    return pd.DataFrame(a_rows), pd.DataFrame(r_rows), pd.DataFrame(tau_rows)


def scf_summaries(
    df_ss: pd.DataFrame,
    df_sr: pd.DataFrame,
    specs: Sequence[SCRM_rSpec],
    unit: str,
) -> pd.DataFrame:
    """Scalar SCF diagnostics per item for interpretation with A/R."""
    rows = []
    grid = df_ss.index.to_numpy(dtype=float)
    for j, sp in enumerate(specs):
        item = j + 1
        Ss = df_ss[item].to_numpy(dtype=float)
        Sr = df_sr[item].to_numpy(dtype=float)
        # mid / high latent behavior
        i0 = int(np.argmin(np.abs(grid - 0.0)))
        i2 = int(np.argmin(np.abs(grid - 2.0)))
        im = int(np.argmin(np.abs(grid + 2.0)))
        # slope proxies: change from -2 to +2
        slope_s = float(Ss[i2] - Ss[im]) / 4.0
        slope_r = float(Sr[i2] - Sr[im]) / 4.0
        rows.append(
            {
                "unit": unit,
                "item": item,
                "m": sp.m,
                "n": sp.n,
                "Ss_at0": float(Ss[i0]),
                "Ss_at2": float(Ss[i2]),
                "Ss_slope_m2_to_p2": slope_s,
                "Ss_minus_m_at0": float(Ss[i0] - sp.m),
                "Sr_at0": float(Sr[i0]),
                "Sr_at2": float(Sr[i2]),
                "Sr_slope_m2_to_p2": slope_r,
                "r_max": int(sp.r_levels.max()),
                "r_min": int(sp.r_levels.min()),
            }
        )
    return pd.DataFrame(rows)


def _setup_mpl_academic() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "axes.linewidth": 0.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _style_axes_academic(ax) -> None:
    ax.set_facecolor("white")
    ax.grid(False)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("black")
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors="black", labelsize=8, length=3.0, width=0.7)


def _bottom_axes_per_column(axes, n_items: int, ncols: int):
    """Return the bottom-most *drawn* axis in each column (handles incomplete last row)."""
    nrows = int(np.ceil(n_items / ncols))
    bottoms = []
    for col in range(ncols):
        bottom_ax = None
        for row in range(nrows - 1, -1, -1):
            j = row * ncols + col
            if j < n_items:
                bottom_ax = axes[row, col]
                break
        if bottom_ax is not None:
            bottoms.append(bottom_ax)
    return bottoms


def _item_param_arrays(sp: SCRM_rSpec, beta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lam = np.asarray(beta[sp.A_slice], dtype=float)
    zet = np.asarray(beta[sp.R_slice], dtype=float)
    tau = np.asarray(beta[sp.b_slice], dtype=float)
    return lam, zet, tau


def _item_param_limits(
    specs: Sequence[SCRM_rSpec],
    *param_sets: Sequence[Sequence[np.ndarray]],
    pad_frac: float = 0.06,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Shared left (lambda, tau) and right (zeta) y-limits across panels."""
    left_vals: list[float] = []
    right_vals: list[float] = []
    for params in param_sets:
        for sp, beta in zip(specs, params):
            lam, zet, tau = _item_param_arrays(sp, beta)
            left_vals.extend(lam.tolist())
            left_vals.extend(tau.tolist())
            right_vals.extend(zet.tolist())
    if not left_vals:
        left_vals = [0.0]
    if not right_vals:
        right_vals = [0.0]

    def _lim(vals: list[float], q: tuple[float, float] = (2.0, 98.0)) -> tuple[float, float]:
        arr = np.asarray(vals, dtype=float)
        lo, hi = float(np.min(arr)), float(np.max(arr))
        if len(arr) >= 8:
            lo, hi = np.percentile(arr, q)
            lo, hi = float(lo), float(hi)
        if abs(hi - lo) < 1e-8:
            pad = max(0.5, abs(lo) * 0.1 + 0.1)
            return lo - pad, hi + pad
        pad = (hi - lo) * pad_frac
        return lo - pad, hi + pad

    return _lim(left_vals), _lim(right_vals)


def _style_twin_axis(ax2) -> None:
    for side in ("top", "left", "bottom"):
        ax2.spines[side].set_visible(True)
        ax2.spines[side].set_color("black")
        ax2.spines[side].set_linewidth(0.8)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color("black")
    ax2.spines["right"].set_linewidth(0.8)
    ax2.tick_params(colors="black", labelsize=7.5, length=2.5, width=0.7)


def _draw_item_param_panel(
    ax,
    ax2,
    sp: SCRM_rSpec,
    beta: np.ndarray,
    *,
    left_ylim: tuple[float, float],
    right_ylim: tuple[float, float],
    beta_compare: np.ndarray | None = None,
    show_left_ylabel: bool = False,
    show_right_ylabel: bool = False,
    title: str | None = None,
) -> None:
    lam, zet, tau = _item_param_arrays(sp, beta)
    s_grid = np.arange(1, sp.n + 1)
    u_grid = np.arange(1, len(tau) + 1)

    ax.plot(s_grid, lam, "o-", color="black", ms=2.6, lw=1.05, zorder=4)
    ax.plot(u_grid, tau, "^:", color="0.45", ms=2.4, lw=1.0, zorder=3)
    ax2.plot(sp.r_levels, zet, "s--", color="0.35", ms=2.6, lw=1.05, zorder=4)

    if beta_compare is not None:
        lam1, zet1, tau1 = _item_param_arrays(sp, beta_compare)
        ax.plot(s_grid, lam1, "o--", color="black", ms=2.4, lw=1.0, alpha=0.55, zorder=3)
        ax.plot(u_grid, tau1, "^--", color="0.45", ms=2.2, lw=0.9, alpha=0.55, zorder=2)
        ax2.plot(sp.r_levels, zet1, "s:", color="0.35", ms=2.4, lw=1.0, alpha=0.55, zorder=3)

    ax.axhline(0, color="0.8", lw=0.45, zorder=1)
    ax2.axhline(0, color="0.8", lw=0.45, zorder=1)
    ax.set_ylim(left_ylim)
    ax2.set_ylim(right_ylim)
    _style_axes_academic(ax)
    _style_twin_axis(ax2)
    ax.tick_params(axis="x", labelbottom=False, labelsize=7.5)
    ax.tick_params(axis="y", labelsize=7.5)
    if show_left_ylabel:
        ax.set_ylabel(r"$\lambda_s,\ \tau_u$", fontsize=8.5)
    else:
        ax.tick_params(axis="y", labelleft=False)
    if show_right_ylabel:
        ax2.set_ylabel(r"$\zeta_r$", fontsize=8.5)
    else:
        ax2.tick_params(axis="y", labelright=False)
        ax2.set_yticklabels([])

    if title:
        ax.set_title(title, fontsize=8.5, pad=2.0)
    if abs(float(zet.max() - zet.min())) < 1e-8:
        ax.text(
            0.96,
            0.08,
            r"$\zeta\equiv 0$",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.5,
        )


def _item_param_figure_grid(
    specs: Sequence[SCRM_rSpec],
    ncols: int = 4,
) -> tuple:
    import matplotlib.pyplot as plt

    N = len(specs)
    ncols = min(ncols, N)
    nrows = int(np.ceil(N / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(2.75 * ncols, 2.05 * nrows + 0.15),
        squeeze=False,
        gridspec_kw={"hspace": 0.42, "wspace": 0.55},
    )
    return fig, axes, N, ncols, nrows


def _save_item_param_figure(fig, out_path: Path, *, title: str, legend_handles) -> Path:
    import matplotlib.pyplot as plt

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=min(4, len(legend_handles)),
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.995),
        handlelength=2.2,
        columnspacing=1.2,
    )
    fig.suptitle(title, fontsize=10.5, y=1.03)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white", pad_inches=0.04)
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white", pad_inches=0.04)
    plt.close(fig)
    return out_path


def plot_scf_sr(
    df_ss: pd.DataFrame,
    df_sr: pd.DataFrame,
    specs: Sequence[SCRM_rSpec],
    out_path: Path,
    *,
    title: str,
    ncols: int = 4,
) -> Path:
    """Publication-style SCF panel: black solid Ss(γ), gray dashed Sr(θ)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    _setup_mpl_academic()

    # Journal-like: ink = meaning; linestyle separates channels
    col_ss = "black"
    col_sr = "0.35"  # dark gray
    col_m = "0.55"

    N = len(specs)
    ncols = min(ncols, N)
    nrows = int(np.ceil(N / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(2.9 * ncols, 2.35 * nrows + 0.35),
        sharex=True,
        squeeze=False,
        gridspec_kw={"hspace": 0.32, "wspace": 0.18},
    )
    grid = df_ss.index.to_numpy(dtype=float)
    y_lo = min(float(df_sr.min().min()) - 0.2, -0.3)
    y_hi = max(float(df_ss.max().max()) + 0.2, max(sp.n for sp in specs) + 0.15)

    for j in range(nrows * ncols):
        ax = axes[j // ncols, j % ncols]
        if j >= N:
            ax.axis("off")
            continue
        sp = specs[j]
        item = j + 1
        Ss = df_ss[item].to_numpy(dtype=float)
        Sr = df_sr[item].to_numpy(dtype=float)
        r_flat = abs(float(Sr.max() - Sr.min())) < 1e-8

        ax.plot(grid, Ss, color=col_ss, ls="-", lw=1.25, zorder=3)
        ax.plot(grid, Sr, color=col_sr, ls="--", lw=1.25, zorder=3)
        ax.axhline(sp.m, color=col_m, lw=0.7, ls=":", zorder=1)
        ax.axhline(0.0, color="0.75", lw=0.5, zorder=1)

        if r_flat:
            ax.text(
                0.96,
                0.10,
                r"$R\equiv 0$",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8,
                color="black",
            )

        _style_axes_academic(ax)
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlim(float(grid.min()), float(grid.max()))
        ax.set_xticks([-4, -2, 0, 2, 4])
        ax.set_title(f"Item {item} ({sp.n}-{sp.m})", fontsize=9, pad=2.5)
        # sharex hides tick labels except on the grid's last row; fix per-column below
        ax.tick_params(axis="x", labelbottom=False)
        if j % ncols == 0:
            ax.set_ylabel(r"Expected score", fontsize=8.5)

    # Label the bottom-most *drawn* panel in each column (not merely the last grid row)
    for ax in _bottom_axes_per_column(axes, N, ncols):
        ax.tick_params(axis="x", labelbottom=True)
        ax.set_xlabel(r"$\phi$  (for $S_s$)  /  $\theta$  (for $S_r$)", fontsize=8.5)

    handles = [
        Line2D([0], [0], color=col_ss, ls="-", lw=1.4, label=r"$S_s(\phi)=\mathrm{E}[s\mid\phi]$"),
        Line2D([0], [0], color=col_sr, ls="--", lw=1.4, label=r"$S_r(\theta)=\mathrm{E}[r\mid\theta]$"),
        Line2D([0], [0], color=col_m, ls=":", lw=0.9, label=r"$m$ (number of keys)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.005),
        columnspacing=1.6,
        handlelength=2.6,
    )
    fig.subplots_adjust(bottom=0.18 if nrows <= 2 else 0.12, top=0.98)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    # also vector-friendly pdf beside png
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_scf_sr_comparison(
    monotonic_ss: pd.DataFrame,
    monotonic_sr: pd.DataFrame,
    relaxed_ss: pd.DataFrame,
    relaxed_sr: pd.DataFrame,
    specs: Sequence[SCRM_rSpec],
    out_path: Path,
    *,
    negative_s_items: Optional[Sequence[int]] = None,
    negative_r_items: Optional[Sequence[int]] = None,
    ncols: int = 5,
) -> Path:
    """SCF panel comparing monotonic and selectively relaxed item fits."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    _setup_mpl_academic()
    negative_s_items = set(negative_s_items or [])
    negative_r_items = set(negative_r_items or [])
    red = "#C7332E"
    black = "black"
    key_color = "0.55"

    item_count = len(specs)
    ncols = min(ncols, item_count)
    nrows = int(np.ceil(item_count / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(2.9 * ncols, 2.35 * nrows + 0.55),
        sharex=True,
        squeeze=False,
        gridspec_kw={"hspace": 0.32, "wspace": 0.18},
    )
    grid = monotonic_ss.index.to_numpy(dtype=float)
    all_s = [monotonic_ss, relaxed_ss]
    all_r = [monotonic_sr, relaxed_sr]
    y_lo = min(min(float(frame.min().min()) for frame in all_r) - 0.2, -0.3)
    y_hi = max(
        max(float(frame.max().max()) for frame in all_s) + 0.2,
        max(spec.n for spec in specs) + 0.15,
    )

    for index in range(nrows * ncols):
        axis = axes[index // ncols, index % ncols]
        if index >= item_count:
            axis.axis("off")
            continue
        item = index + 1
        spec = specs[index]
        axis.plot(grid, monotonic_ss[item], color=black, ls=":", lw=1.15, zorder=2)
        axis.plot(grid, monotonic_sr[item], color=black, ls="-.", lw=1.15, zorder=2)
        axis.plot(
            grid,
            relaxed_ss[item],
            color=red if item in negative_s_items else black,
            ls="-",
            lw=1.35,
            zorder=3,
        )
        axis.plot(
            grid,
            relaxed_sr[item],
            color=red if item in negative_r_items else black,
            ls="--",
            lw=1.35,
            zorder=3,
        )
        axis.axhline(spec.m, color=key_color, lw=0.7, ls=":", zorder=1)
        axis.axhline(0.0, color="0.75", lw=0.5, zorder=1)
        _style_axes_academic(axis)
        axis.set_ylim(y_lo, y_hi)
        axis.set_xlim(float(grid.min()), float(grid.max()))
        axis.set_xticks([-4, -2, 0, 2, 4])
        axis.set_title(f"Item {item} ({spec.n}-{spec.m})", fontsize=9, pad=2.5)
        axis.tick_params(axis="x", labelbottom=False)
        if index % ncols == 0:
            axis.set_ylabel("Expected score", fontsize=8.5)

    for axis in _bottom_axes_per_column(axes, item_count, ncols):
        axis.tick_params(axis="x", labelbottom=True)
        axis.set_xlabel(r"$\phi$  (for $S_s$)  /  $\theta$  (for $S_r$)", fontsize=8.5)

    handles = [
        Line2D([0], [0], color=black, ls=":", lw=1.3, label=r"Monotonic $S_s(\phi)$"),
        Line2D([0], [0], color=black, ls="-.", lw=1.3, label=r"Monotonic $S_r(\theta)$"),
        Line2D([0], [0], color=black, ls="-", lw=1.5, label=r"Relaxed $S_s(\phi)$"),
        Line2D([0], [0], color=black, ls="--", lw=1.5, label=r"Relaxed $S_r(\theta)$"),
        Line2D([0], [0], color=red, ls="-", lw=1.5, label="Negative-increment channel"),
        Line2D([0], [0], color=key_color, ls=":", lw=0.9, label=r"$m$ (number of keys)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.005),
        columnspacing=1.5,
        handlelength=2.7,
    )
    fig.subplots_adjust(bottom=0.21 if nrows <= 2 else 0.15, top=0.98)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_AR_curves(
    specs: Sequence[SCRM_rSpec],
    params: Sequence[np.ndarray],
    out_path: Path,
    *,
    title: str,
    ncols: int = 4,
) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    _setup_mpl_academic()
    left_ylim, right_ylim = _item_param_limits(specs, params)
    fig, axes, N, ncols, nrows = _item_param_figure_grid(specs, ncols=ncols)

    for j in range(nrows * ncols):
        ax = axes[j // ncols, j % ncols]
        if j >= N:
            ax.axis("off")
            continue
        sp = specs[j]
        ax2 = ax.twinx()
        _draw_item_param_panel(
            ax,
            ax2,
            sp,
            params[j],
            left_ylim=left_ylim,
            right_ylim=right_ylim,
            show_left_ylabel=(j % ncols == 0),
            show_right_ylabel=(j % ncols == ncols - 1),
            title=f"Item {j + 1} ({sp.n}-{sp.m})",
        )

    for ax in _bottom_axes_per_column(axes, N, ncols):
        ax.tick_params(axis="x", labelbottom=True)
        ax.set_xlabel(r"$s$ / state $u$ / $r$", fontsize=8)
    bottom_ids = {id(ax) for ax in _bottom_axes_per_column(axes, N, ncols)}
    for j in range(N):
        ax = axes[j // ncols, j % ncols]
        if id(ax) not in bottom_ids:
            ax.set_xticklabels([])

    handles = [
        Line2D([0], [0], color="black", marker="o", ls="-", lw=1.1, ms=3.0, label=r"$\lambda_s$"),
        Line2D([0], [0], color="0.45", marker="^", ls=":", lw=1.0, ms=3.0, label=r"$\tau_u$"),
        Line2D([0], [0], color="0.35", marker="s", ls="--", lw=1.1, ms=3.0, label=r"$\zeta_r$"),
    ]
    return _save_item_param_figure(fig, out_path, title=title, legend_handles=handles)


def plot_AR_curves_rho_compare(
    specs: Sequence[SCRM_rSpec],
    params_rho0: Sequence[np.ndarray],
    params_free: Sequence[np.ndarray],
    out_path: Path,
    *,
    title: str,
    rho_hat: float,
    ncols: int = 4,
) -> Path:
    r"""Overlay $\lambda,\zeta,\tau$ from rho=0 (solid) vs free-rho (dashed) fits."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    _setup_mpl_academic()
    left_ylim, right_ylim = _item_param_limits(specs, params_rho0, params_free)
    fig, axes, N, ncols, nrows = _item_param_figure_grid(specs, ncols=ncols)

    for j in range(nrows * ncols):
        ax = axes[j // ncols, j % ncols]
        if j >= N:
            ax.axis("off")
            continue
        sp = specs[j]
        ax2 = ax.twinx()
        lam0, zet0, _ = _item_param_arrays(sp, params_rho0[j])
        lam1, zet1, _ = _item_param_arrays(sp, params_free[j])
        ra = _vec_corr_overlay(lam0, lam1)
        rz = _vec_corr_overlay(zet0, zet1)
        _draw_item_param_panel(
            ax,
            ax2,
            sp,
            params_rho0[j],
            beta_compare=params_free[j],
            left_ylim=left_ylim,
            right_ylim=right_ylim,
            show_left_ylabel=(j % ncols == 0),
            show_right_ylabel=(j % ncols == ncols - 1),
            title=rf"Item {j + 1} ({sp.n}-{sp.m}); $r(\lambda)$={ra:.3f}, $r(\zeta)$={rz:.3f}",
        )

    for ax in _bottom_axes_per_column(axes, N, ncols):
        ax.tick_params(axis="x", labelbottom=True)
        ax.set_xlabel(r"$s$ / state $u$ / $r$", fontsize=8)
    bottom_ids = {id(ax) for ax in _bottom_axes_per_column(axes, N, ncols)}
    for j in range(N):
        ax = axes[j // ncols, j % ncols]
        if id(ax) not in bottom_ids:
            ax.set_xticklabels([])

    handles = [
        Line2D([0], [0], color="black", marker="o", ls="-", lw=1.1, ms=3.0, label=r"$\rho=0$"),
        Line2D(
            [0],
            [0],
            color="black",
            marker="o",
            ls="--",
            lw=1.0,
            ms=3.0,
            alpha=0.65,
            label=rf"free $\hat\rho={rho_hat:.2f}$",
        ),
        Line2D([0], [0], color="0.45", marker="^", ls=":", lw=1.0, ms=3.0, label=r"$\tau_u$"),
        Line2D([0], [0], color="0.35", marker="s", ls="--", lw=1.1, ms=3.0, label=r"$\zeta_r$"),
    ]
    return _save_item_param_figure(fig, out_path, title=title, legend_handles=handles)


def _vec_corr_overlay(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if len(a) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def run_unit_scf(
    unit: str,
    *,
    est_cov: bool = True,
    rho_for_scf: Optional[float] = None,
    K: int = 301,
) -> Dict:
    from analysis.diagnostics.load_units import load_unit
    from estimators.scrm_r.fit_ar import fit_scrm_r_ar

    ensure_out_dirs()
    out_dir = OUT_EMP / unit / "scf_sr"
    out_dir.mkdir(parents=True, exist_ok=True)

    P, N, m, n, sd, ri = load_unit(unit)
    m, n, sd = list(m), list(n), list(sd)
    fit = fit_scrm_r_ar(P, N, m, n, sd, ri, est_cov=est_cov, verbose=False)
    specs = fit["specs"]
    params = fit["params"]
    cov = float(fit["cov_est"])
    rho = float(cov if rho_for_scf is None else rho_for_scf)

    df_ss, df_sr, _ = scf_sr_scrm_r(specs, params, rho=rho, K=K)
    a_tab, r_tab, tau_tab = channel_tables(specs, params, unit)
    summ = scf_summaries(df_ss, df_sr, specs, unit)
    # attach A/R ranges
    for i, sp in enumerate(specs):
        lam, zet, _ = _item_param_arrays(sp, params[i])
        summ.loc[summ.item == i + 1, "A_range"] = float(lam.max() - lam.min())
        summ.loc[summ.item == i + 1, "R_range"] = float(zet.max() - zet.min())
        summ.loc[summ.item == i + 1, "R_over_A"] = float(
            (zet.max() - zet.min()) / max(lam.max() - lam.min(), 1e-8)
        )

    df_ss.to_csv(out_dir / "Ss_vs_gamma.csv")
    df_sr.to_csv(out_dir / "Sr_vs_theta.csv")
    a_tab.to_csv(out_dir / "lambda_s_levels.csv", index=False)
    r_tab.to_csv(out_dir / "zeta_r_levels.csv", index=False)
    tau_tab.to_csv(out_dir / "tau_u_levels.csv", index=False)
    # legacy aliases
    a_tab.rename(columns={"lambda_s": "A"}).to_csv(out_dir / "A_levels.csv", index=False)
    r_tab.rename(columns={"zeta_r": "R"}).to_csv(out_dir / "R_levels.csv", index=False)
    summ.to_csv(out_dir / "scf_summary.csv", index=False)

    plot_scf_sr(
        df_ss,
        df_sr,
        specs,
        out_dir / "scf_sr.png",
        title=rf"{unit}: Subcategory characteristic functions under SCRM-r ($\rho={rho:.2f}$)",
    )
    plot_AR_curves(
        specs,
        params,
        out_dir / "AR_curves.png",
        title=rf"{unit}: Estimated loadings $\lambda_s$, $\zeta_r$, $\tau_u$",
    )
    meta = {
        "unit": unit,
        "est_cov": est_cov,
        "cov_est": cov,
        "rho_scf": rho,
        "LL": float(fit["modelfit"]["LogLik"]),
        "dir": str(out_dir),
    }
    (out_dir / "meta.json").write_text(
        __import__("json").dumps(meta, indent=2), encoding="utf-8"
    )
    return {"meta": meta, "summary": summ, "out_dir": out_dir, "fit": fit}
