#!/usr/bin/env python
"""
Empirical Fisher dashboard: I, SE, κ_I, det on one figure (SCRM-r & SCRM-h).

Layout: rows = Unit1/Unit2 × model; columns = four paper metrics.
Each cell is a (γ, θ) contour heatmap.

Usage (from scrm_linked/):
    python -m plot.fisher_dashboard
    python -m plot.fisher_dashboard --models SCRM-r,SCRM-h
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import FixedLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from estimators.scrm_h.fit_ar import fit_scrm_h  # noqa: E402
from estimators.scrm_h.fisher import make_latent_grid as make_latent_grid_h  # noqa: E402
from estimators.scrm_h.fisher import test_fisher as test_fisher_h  # noqa: E402
from estimators.scrm_r.data import load_empirical, slice_unit  # noqa: E402
from estimators.scrm_r.fisher import make_latent_grid as make_latent_grid_r  # noqa: E402
from estimators.scrm_r.fisher import test_fisher as test_fisher_r  # noqa: E402
from estimators.scrm_r.fit import fit_scrm_r  # noqa: E402

OUT = ROOT / "output" / "plot"
OUT.mkdir(parents=True, exist_ok=True)

BORDER = (-4.0, 4.0)
K_GRID = 81
CLIP_SE = 3.0


def _reshape(vec: np.ndarray) -> np.ndarray:
    return vec.reshape(K_GRID, K_GRID).T


def _levels_pos(z: np.ndarray, base: list[float]) -> list[float]:
    x = z[np.isfinite(z) & (z > 0)]
    if x.size == 0:
        return base[:4]
    hi = float(np.nanpercentile(x, 99))
    levels = [lv for lv in base if lv <= hi * 1.05]
    if not levels:
        levels = [float(np.nanmin(x)), hi]
    elif levels[-1] < hi:
        levels.append(float(np.ceil(hi)))
    return levels


def _kappa_surface(info: dict) -> np.ndarray:
    denom = np.sqrt(np.maximum(info["I_gg"] * info["I_tt"], 1e-24))
    return np.abs(info["I_gt"]) / denom


def _fit_unit_model(unit: str, model: str, data) -> dict:
    P0, _, m_all, n_all, sd_all, ri_all = data
    P, N, m, n, sd, ri = slice_unit(P0, m_all, n_all, sd_all, ri_all, unit)
    if model == "SCRM-r":
        out = fit_scrm_r(P, N, m, n, sd, ri, verbose=False)
        g_flat, t_flat, g_1d, t_1d = make_latent_grid_r(BORDER, K=K_GRID)
        info = test_fisher_r(out["specs"], out["params"], g_flat, t_flat)
    else:
        out = fit_scrm_h(P, N, m, n, sd, ri, verbose=False)
        g_flat, t_flat, g_1d, t_1d = make_latent_grid_h(BORDER, K=K_GRID)
        info = test_fisher_h(out["specs"], out["params"], g_flat, t_flat)
    return {
        "unit": unit,
        "model": model,
        "theta": t_1d,
        "gamma": g_1d,
        "I_theta_joint": _reshape(info["I_theta_given_gamma"]),
        "se_theta": np.clip(_reshape(info["se_theta_given_gamma"]), 0.0, CLIP_SE),
        "kappa_I": _reshape(_kappa_surface(info)),
        "det": _reshape(np.maximum(info["det"], 0.0)),
    }


def _panel(ax, th, ga, z, title: str, *, cmap: str, levels: list[float], log_scale: bool = False):
    zz = np.asarray(z, dtype=np.float64)
    if log_scale:
        zz = np.log10(np.maximum(zz, 1e-12))
        levels = [np.log10(max(lv, 1e-12)) for lv in levels]
    norm = BoundaryNorm(levels, ncolors=256, clip=True)
    cs = ax.contourf(th, ga, zz, levels=levels, cmap=cmap, norm=norm, extend="max")
    ax.contour(th, ga, zz, levels=levels, colors="k", linewidths=0.2, alpha=0.25)
    cb = ax.figure.colorbar(cs, ax=ax, ticks=levels, pad=0.02, fraction=0.046)
    cb.ax.yaxis.set_major_locator(FixedLocator(levels))
    cb.ax.tick_params(labelsize=6)
    ax.set_xlim(BORDER)
    ax.set_ylim(BORDER)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9)
    ax.set_xticks(np.arange(-4, 5, 2))
    ax.set_yticks(np.arange(-4, 5, 2))


def plot_dashboard(mats: dict[tuple[str, str], dict], out_stem: str = "fisher_dashboard_emp") -> None:
    units = ("Unit1", "Unit2")
    models = tuple(sorted({k[1] for k in mats}))
    metric_specs = [
        ("I_theta_joint", r"$I_{\theta\mid\gamma}$", "plasma", [0.5, 1, 2, 5, 10, 20, 50, 100], False),
        ("se_theta", r"$\mathrm{SE}(\theta\mid\gamma)$", "cividis_r", [0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0], False),
        ("kappa_I", r"$\kappa_I$", "magma", [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9], False),
        ("det", r"$\det I$", "viridis", [0.1, 1, 5, 10, 25, 50, 100, 200, 400], True),
    ]

    n_rows = len(units) * len(models)
    fig, axes = plt.subplots(n_rows, 4, figsize=(14.5, 3.2 * n_rows), constrained_layout=True)
    if n_rows == 1:
        axes = np.asarray([axes])

    row_idx = 0
    for unit in units:
        for model in models:
            d = mats[(unit, model)]
            for col, (key, label, cmap, base_levels, log_scale) in enumerate(metric_specs):
                z = d[key]
                lv = _levels_pos(z, base_levels) if key != "kappa_I" else base_levels
                title = f"{unit} · {model}\n{label}"
                ylab = unit if col == 0 else False
                _panel(axes[row_idx, col], d["theta"], d["gamma"], z, title, cmap=cmap, levels=lv, log_scale=log_scale)
                if col == 0:
                    axes[row_idx, col].set_ylabel(r"$\gamma$", fontsize=10)
                axes[row_idx, col].set_xlabel(r"$\theta$", fontsize=9)
            row_idx += 1

    fig.suptitle(
        r"Fisher information dashboard (empirical): $I_{\theta\mid\gamma}$, "
        r"$\mathrm{SE}(\theta\mid\gamma)$, $\kappa_I$, $\det I$",
        fontsize=13,
        y=1.01,
    )
    png = OUT / f"{out_stem}.png"
    pdf = OUT / f"{out_stem}.pdf"
    fig.savefig(png, dpi=200, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {png}")
    print(f"Wrote {pdf}")


def export_scalar_table(mats: dict[tuple[str, str], dict]) -> pd.DataFrame:
    rows = []
    for (unit, model), d in mats.items():
        mid = K_GRID // 2
        rows.append(
            {
                "unit": unit,
                "model": model,
                "I_theta_joint_at_0": float(d["I_theta_joint"][mid, mid]),
                "se_theta_at_0": float(d["se_theta"][mid, mid]),
                "kappa_I_at_0": float(d["kappa_I"][mid, mid]),
                "det_at_0": float(d["det"][mid, mid]),
                "mean_I_theta_joint": float(np.mean(d["I_theta_joint"])),
                "mean_se_theta": float(np.mean(d["se_theta"])),
                "mean_kappa_I": float(np.mean(d["kappa_I"])),
                "mean_det": float(np.mean(d["det"])),
            }
        )
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Empirical Fisher dashboard (4 metrics, one figure)")
    ap.add_argument("--models", default="SCRM-r,SCRM-h")
    args = ap.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    print("Loading empirical data and fitting …", flush=True)
    data = load_empirical()
    mats = {}
    for unit in ("Unit1", "Unit2"):
        for model in models:
            print(f"  {unit} / {model}", flush=True)
            mats[(unit, model)] = _fit_unit_model(unit, model, data)

    plot_dashboard(mats)
    tbl = export_scalar_table(mats)
    tbl.to_csv(OUT / "fisher_dashboard_emp_scalars.csv", index=False)
    print(tbl.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
