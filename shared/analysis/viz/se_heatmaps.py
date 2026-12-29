#!/usr/bin/env python
"""
SCRM-r SE heatmaps on (γ,θ), styled like detinfo.pdf dual Unit panels.

Produces:
  1) 2×2: Unit × {SE_γ, SE_θ} from I^{-1}  (joint asymptotic SE)
  2) Dual panel: SE(θ|γ)  Unit1 | Unit2     (achievement, GPCM-aligned)
  3) Dual panel: SE(γ|θ)  Unit1 | Unit2     (calibration)

Usage (from project root = this folder):
    python -m plot.se_heatmaps
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import FixedLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from estimators.scrm_r.data import load_empirical, slice_unit
from estimators.scrm_r.fisher import make_latent_grid, test_fisher
from estimators.scrm_r.fit import fit_scrm_r

OUT = ROOT / "output" / "plot"
OUT.mkdir(parents=True, exist_ok=True)

BORDER = (-4.0, 4.0)
K_GRID = 81
SE_CLIP = 3.0  # display cap where I is nearly singular


def _se_levels(arr: np.ndarray) -> list[float]:
    """Uneven levels for SE (smaller = better); clip-aware."""
    x = arr[np.isfinite(arr)]
    x = x[x > 0]
    if x.size == 0:
        return [0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0]
    hi = min(float(np.nanpercentile(x, 98)), SE_CLIP)
    base = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0]
    levels = [lv for lv in base if lv <= hi + 1e-9]
    if len(levels) < 4:
        levels = [0.2, 0.5, 1.0, 1.5, 2.0, 3.0]
    if levels[-1] < hi:
        levels.append(float(np.ceil(hi * 10) / 10))
    return levels


def _reshape_g_th(vec: np.ndarray) -> np.ndarray:
    """Flat (meshgrid xy) → Z[γ, θ] for contourf(θ, γ, Z)."""
    return vec.reshape(K_GRID, K_GRID).T


def collect_unit(unit: str, data) -> dict:
    P0, _, m_all, n_all, sd_all, ri_all = data
    P, N, m, n, sd, ri = slice_unit(P0, m_all, n_all, sd_all, ri_all, unit)
    out = fit_scrm_r(P, N, m, n, sd, ri, verbose=False)
    g_flat, t_flat, g_1d, t_1d = make_latent_grid(BORDER, K=K_GRID)
    info = test_fisher(out["specs"], out["params"], g_flat, t_flat)

    def clip(z):
        return np.clip(np.asarray(z, dtype=np.float64), 0.0, SE_CLIP)

    return {
        "theta": t_1d,
        "gamma": g_1d,
        "se_gamma": clip(_reshape_g_th(info["se_gamma"])),
        "se_theta": clip(_reshape_g_th(info["se_theta"])),
        "se_gamma_given_theta": clip(_reshape_g_th(info["se_gamma_given_theta"])),
        "se_theta_given_gamma": clip(_reshape_g_th(info["se_theta_given_gamma"])),
        "section": "short_14" if unit == "Unit1" else "short_10",
        "neg2ll": float(out["modelfit"]["-2LL"]),
    }


def _contour_panel(ax, th, ga, z, title: str, ylabel: bool = True):
    levels = _se_levels(z)
    # cividis_r: bright = small SE = better precision (aligned with det-I intuition)
    norm = BoundaryNorm(levels, ncolors=256, clip=True)
    cs = ax.contourf(th, ga, z, levels=levels, cmap="cividis_r", norm=norm, extend="max")
    ax.contour(th, ga, z, levels=levels, colors="k", linewidths=0.25, alpha=0.3)
    cb = ax.figure.colorbar(cs, ax=ax, ticks=levels, pad=0.02, fraction=0.046)
    cb.ax.yaxis.set_major_locator(FixedLocator(levels))
    cb.ax.tick_params(labelsize=7)
    ax.set_xlim(BORDER)
    ax.set_ylim(BORDER)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\theta$", fontsize=11)
    if ylabel:
        ax.set_ylabel(r"$\gamma$", fontsize=11)
    ax.set_title(title, fontsize=11)
    ax.set_xticks(np.arange(-4, 5, 2))
    ax.set_yticks(np.arange(-4, 5, 2))
    return cs


def plot_2x2(mats: dict) -> None:
    """Rows = Unit1/2; cols = SE_γ, SE_θ (joint I^{-1})."""
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.4), constrained_layout=True)
    specs = [
        (0, 0, "Unit1", "se_gamma", r"Test Unit 1 — $\mathrm{SE}_\gamma$"),
        (0, 1, "Unit1", "se_theta", r"Test Unit 1 — $\mathrm{SE}_\theta$"),
        (1, 0, "Unit2", "se_gamma", r"Test Unit 2 — $\mathrm{SE}_\gamma$"),
        (1, 1, "Unit2", "se_theta", r"Test Unit 2 — $\mathrm{SE}_\theta$"),
    ]
    for r, c, unit, key, title in specs:
        d = mats[unit]
        _contour_panel(axes[r, c], d["theta"], d["gamma"], d[key], title, ylabel=(c == 0))

    fig.suptitle(
        r"SCRM-r asymptotic SE from $I(\gamma,\theta)^{-1}$ "
        r"(bright = smaller SE; clipped at " + f"{SE_CLIP:g})",
        fontsize=12,
    )
    _save(fig, "scrm_r_se_heatmaps_2x2")


def plot_dual(mats: dict, key: str, label: str, fname: str) -> None:
    """Unit1 | Unit2 dual panel (detinfo layout)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.6), constrained_layout=True)
    for ax, unit, title in zip(
        axes,
        ("Unit1", "Unit2"),
        ("Test Unit 1", "Test Unit 2"),
    ):
        d = mats[unit]
        _contour_panel(ax, d["theta"], d["gamma"], d[key], f"{title} — {label}")

    fig.suptitle(
        rf"SCRM-r {label}  (bright = smaller SE; clipped at {SE_CLIP:g})",
        fontsize=12,
        y=1.02,
    )
    _save(fig, fname)


def _save(fig, stem: str) -> None:
    png = OUT / f"{stem}.png"
    pdf = OUT / f"{stem}.pdf"
    fig.savefig(png, dpi=200, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")


def main() -> int:
    print("Fitting SCRM-r & building SE surfaces …")
    data = load_empirical()
    mats = {}
    for unit in ("Unit1", "Unit2"):
        print(f"  {unit} …")
        mats[unit] = collect_unit(unit, data)
        d = mats[unit]
        print(
            f"    -2LL={d['neg2ll']:.2f}  "
            f"SE_θ median={np.median(d['se_theta']):.3f}  "
            f"SE_γ median={np.median(d['se_gamma']):.3f}"
        )
        # export grid
        G, T = np.meshgrid(d["gamma"], d["theta"], indexing="ij")
        pd.DataFrame(
            {
                "unit": unit,
                "section": d["section"],
                "gamma": G.ravel(),
                "theta": T.ravel(),
                "se_gamma": d["se_gamma"].ravel(),
                "se_theta": d["se_theta"].ravel(),
                "se_gamma_given_theta": d["se_gamma_given_theta"].ravel(),
                "se_theta_given_gamma": d["se_theta_given_gamma"].ravel(),
            }
        ).to_csv(OUT / f"scrm_r_se_grid_{d['section']}.csv", index=False)

    plot_2x2(mats)
    plot_dual(
        mats,
        "se_theta_given_gamma",
        r"$\mathrm{SE}(\theta\mid\gamma)$",
        "scrm_r_se_theta_given_gamma",
    )
    plot_dual(
        mats,
        "se_gamma_given_theta",
        r"$\mathrm{SE}(\gamma\mid\theta)$",
        "scrm_r_se_gamma_given_theta",
    )
    print(f"\nDone → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
