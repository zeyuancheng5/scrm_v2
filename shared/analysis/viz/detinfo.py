#!/usr/bin/env python
"""
Plot det I(γ,θ) heatmaps for SCRM-r, styled like
Comments to the Author/materials/detinfo.pdf (SCRM φ–θ panels).

Usage (from project root = this folder):
    python -m plot.detinfo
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
K_GRID = 81  # denser than compare script for smoother contours


def _levels_for(det: np.ndarray, unit: str) -> list[float]:
    """Paper-like uneven levels; upper end tracks this unit's scale."""
    dmax = float(np.nanpercentile(det[det > 0], 99.5)) if np.any(det > 0) else 1.0
    if unit == "Unit1":
        # SCRM ref went ~150; SCRM_r peak can be higher — keep readable steps
        base = [0.1, 1, 5, 10, 25, 50, 100, 150, 250, 400]
    else:
        base = [0.1, 1, 2, 5, 10, 15, 25, 50, 75, 100, 120]
    levels = [lv for lv in base if lv < dmax * 1.05]
    if not levels or levels[-1] < dmax:
        # round up last tick
        top = float(np.ceil(dmax / 5.0) * 5.0) if dmax > 10 else float(np.ceil(dmax))
        if not levels or top > levels[-1]:
            levels.append(top)
    if levels[0] > 0.1:
        levels = [0.1] + levels
    return levels


def det_matrix_from_fit(unit: str, data) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    P0, _, m_all, n_all, sd_all, ri_all = data
    P, N, m, n, sd, ri = slice_unit(P0, m_all, n_all, sd_all, ri_all, unit)
    out = fit_scrm_r(P, N, m, n, sd, ri, verbose=False)
    g_flat, t_flat, g_1d, t_1d = make_latent_grid(BORDER, K=K_GRID)
    info = test_fisher(out["specs"], out["params"], g_flat, t_flat)
    # meshgrid xy: row i = θ[i], col j = γ[j] → for contourf(θ, γ, Z) need Z[γ, θ]
    det_th_g = info["det"].reshape(K_GRID, K_GRID)  # [i,j] at (θ=t[i], γ=g[j])
    det_g_th = det_th_g.T  # [row,col] at (γ=g[row], θ=t[col])
    return t_1d, g_1d, det_g_th, out["modelfit"]


def try_load_grid(section: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    path = OUT / f"scrm_r_fisher_grid_{section}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    g_vals = np.sort(df["gamma"].unique())
    t_vals = np.sort(df["theta"].unique())
    # pivot: index=gamma (y), columns=theta (x)
    piv = df.pivot_table(index="gamma", columns="theta", values="det", aggfunc="mean")
    piv = piv.reindex(index=g_vals, columns=t_vals)
    return t_vals, g_vals, piv.to_numpy(dtype=np.float64)


def plot_panels(mats: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
    """
    mats[unit] = (theta_1d, gamma_1d, det[gamma, theta])
    Layout mirrors detinfo.pdf: Unit1 | Unit2, x=θ, y=γ (was φ).
    """
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.6), constrained_layout=True)
    order = [("Unit1", "Test Unit 1"), ("Unit2", "Test Unit 2")]

    for ax, (unit, title) in zip(axes, order):
        th, ga, det = mats[unit]
        levels = _levels_for(det, unit)
        norm = BoundaryNorm(levels, ncolors=256, clip=True)
        cs = ax.contourf(
            th, ga, det, levels=levels, cmap="cividis", norm=norm, extend="max"
        )
        # light contour lines like the reference
        ax.contour(
            th, ga, det, levels=levels, colors="k", linewidths=0.25, alpha=0.35
        )
        cb = fig.colorbar(cs, ax=ax, ticks=levels, pad=0.02, fraction=0.046)
        cb.ax.yaxis.set_major_locator(FixedLocator(levels))
        cb.ax.tick_params(labelsize=8)
        ax.set_xlim(BORDER)
        ax.set_ylim(BORDER)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$\theta$", fontsize=12)
        ax.set_ylabel(r"$\gamma$", fontsize=12)
        ax.set_title(title, fontsize=13)
        ax.set_xticks(np.arange(-4, 5, 2))
        ax.set_yticks(np.arange(-4, 5, 2))

    fig.suptitle(
        r"SCRM-r determinants of the test information matrices $\det I(\gamma,\theta)$",
        fontsize=12,
        y=1.02,
    )

    png = OUT / "scrm_r_detinfo.png"
    pdf = OUT / "scrm_r_detinfo.pdf"
    fig.savefig(png, dpi=200, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")


def main() -> int:
    mats = {}
    # Prefer recomputing on denser grid for smooth contours
    print("Loading data & fitting SCRM-r for det I grids …")
    data = load_empirical()
    for unit, section in (("Unit1", "short_14"), ("Unit2", "short_10")):
        print(f"  {unit} …")
        th, ga, det, mf = det_matrix_from_fit(unit, data)
        mats[unit] = (th, ga, det)
        # save dense grid for reuse
        G, T = np.meshgrid(ga, th, indexing="ij")  # G[γ,θ], T[γ,θ]
        pd.DataFrame(
            {
                "unit": unit,
                "section": section,
                "gamma": G.ravel(),
                "theta": T.ravel(),
                "det": det.ravel(),
            }
        ).to_csv(OUT / f"scrm_r_det_grid_dense_{section}.csv", index=False)
        print(f"    -2LL={mf['-2LL']:.2f}  det max={det.max():.1f}  det(0,0)≈"
              f"{det[np.argmin(ga**2), np.argmin(th**2)]:.2f}")

    plot_panels(mats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
