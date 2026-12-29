"""Compare rho-free item characteristic curves against the coupled SCF.

Quantifies two distinct layers where rho enters:
1. Formula layer: integrating out the other dimension with f(theta|phi; rho)
   versus rho-free item descriptions (fixed slice theta=0, multi-slice
   theta in {-1, 0, +1}, independent reference rho=0, and 2D surface).
2. Estimation layer: item parameters (b, a, rho_r) fitted jointly with free
   rho versus constrained rho=0.

Outputs:
  new-results/SCFs_rho/output/tables/rho_free_curve_comparison.csv
  new-results/SCFs_rho/output/figs/fig5_rho_free_item_curves.png
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import scf_core as sc  # noqa: E402

EMP_ROOT = "new-results/Empirical_rerun"
LRT_ROOT = "new-results/Empirical_Analysis/output"
OUT = "new-results/SCFs_rho/output"
TAB = os.path.join(OUT, "tables")
FIG = os.path.join(OUT, "figs")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

GRID = np.linspace(-3.5, 3.5, 141)


def load_lrt_items(unit: int, mode: str) -> list[sc.ItemParams]:
    meta = json.load(open(f"{EMP_ROOT}/data/empirical/truth_Unit{unit}.json"))
    z = np.load(f"{LRT_ROOT}/nested_lrt_params_Unit{unit}.npz", allow_pickle=True)
    out = []
    for k in range(int(meta["N"])):
        vec = z[f"SCRM|{mode}|{k}"]
        ip = sc.unpack_params(vec, meta["state_design"][k], int(meta["n_design"][k]),
                              a_fix_first=False)
        ip.item = k
        out.append(ip)
    return out


def slice_s(ip: sc.ItemParams, phi: np.ndarray, theta_val: float) -> np.ndarray:
    th = np.full_like(phi, float(theta_val))
    return sc.state_probs(ip, phi, th) @ ip.s_vals


def slice_r(ip: sc.ItemParams, theta: np.ndarray, phi_val: float) -> np.ndarray:
    ph = np.full_like(theta, float(phi_val))
    return sc.state_probs(ip, ph, theta) @ ip.r_vals


def rms(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((x - y) ** 2)))


def main() -> None:
    rows = []
    cache = {}

    for unit in (1, 2):
        meta = json.load(open(f"{EMP_ROOT}/data/empirical/truth_Unit{unit}.json"))
        rh = float(meta["models"]["SCRM"]["rho"])
        items_free = load_lrt_items(unit, "rho_free")
        items_zero = load_lrt_items(unit, "rho0")
        cache[unit] = (rh, items_free, items_zero)

        for ip_f, ip_0 in zip(items_free, items_zero):
            # s-channel curves
            sl_s_f = slice_s(ip_f, GRID, 0.0)
            sl_s_0 = slice_s(ip_0, GRID, 0.0)
            scf0_s_f = sc.scf_s(ip_f, GRID, 0.0)
            scf0_s_0 = sc.scf_s(ip_0, GRID, 0.0)
            scfh_s_f = sc.scf_s(ip_f, GRID, rh)

            # r-channel curves
            sl_r_f = slice_r(ip_f, GRID, 0.0)
            sl_r_0 = slice_r(ip_0, GRID, 0.0)
            scf0_r_f = sc.scf_r(ip_f, GRID, 0.0)
            scf0_r_0 = sc.scf_r(ip_0, GRID, 0.0)
            scfh_r_f = sc.scf_r(ip_f, GRID, rh)

            rows.append({
                "unit": f"Unit{unit}",
                "item": ip_f.item + 1,
                "rho_hat": rh,
                "span_slice0_s": float(sl_s_f.max() - sl_s_f.min()),
                "span_scf0_s": float(scf0_s_f.max() - scf0_s_f.min()),
                "span_scfhat_s": float(scfh_s_f.max() - scfh_s_f.min()),
                "rms_formula_slice0_vs_scf0_s": rms(sl_s_f, scf0_s_f),
                "rms_formula_scf0_vs_scfhat_s": rms(scf0_s_f, scfh_s_f),
                "rms_est_slice0_s": rms(sl_s_f, sl_s_0),
                "rms_est_scf0_s": rms(scf0_s_f, scf0_s_0),
                "span_slice0_r": float(sl_r_f.max() - sl_r_f.min()),
                "span_scf0_r": float(scf0_r_f.max() - scf0_r_f.min()),
                "span_scfhat_r": float(scfh_r_f.max() - scfh_r_f.min()),
                "rms_formula_slice0_vs_scf0_r": rms(sl_r_f, scf0_r_f),
                "rms_formula_scf0_vs_scfhat_r": rms(scf0_r_f, scfh_r_f),
                "rms_est_slice0_r": rms(sl_r_f, sl_r_0),
                "rms_est_scf0_r": rms(scf0_r_f, scf0_r_0),
            })

    out_csv = os.path.join(TAB, "rho_free_curve_comparison.csv")
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Wrote {out_csv} ({len(rows)} rows)")

    for u in ("Unit1", "Unit2"):
        sub = [r for r in rows if r["unit"] == u]
        print(f"=== {u} summary ===")
        for col in (
            "rms_formula_slice0_vs_scf0_s",
            "rms_formula_scf0_vs_scfhat_s",
            "rms_est_slice0_s",
            "rms_est_scf0_s",
            "rms_formula_slice0_vs_scf0_r",
            "rms_formula_scf0_vs_scfhat_r",
            "rms_est_slice0_r",
            "rms_est_scf0_r",
        ):
            vals = [r[col] for r in sub]
            print(f"  {col}: mean={np.mean(vals):.4f}, max={np.max(vals):.4f}")

    _make_plot(cache, rows)


def _make_plot(cache, rows) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))

    # Panel (a): Unit 2, Item 3, S_s curves
    rh2, items2_f, items2_0 = cache[2]
    ip2_f, ip2_0 = items2_f[2], items2_0[2]  # Item 3 (0-indexed 2)
    ax = axes[0, 0]
    ax.plot(GRID, slice_s(ip2_f, GRID, -1.0), ls="--", lw=1.1, color="#74a9cf", label=r"slice $\theta=-1$ (no $\rho$)")
    ax.plot(GRID, slice_s(ip2_f, GRID, 1.0), ls="--", lw=1.1, color="#2b8cbe", label=r"slice $\theta=+1$ (no $\rho$)")
    ax.plot(GRID, slice_s(ip2_f, GRID, 0.0), lw=2.2, color="#1b7837", label=r"slice $\theta=0$ ($\rho$-free params)")
    ax.plot(GRID, slice_s(ip2_0, GRID, 0.0), ls=":", lw=2.0, color="#111111", label=r"slice $\theta=0$ ($\rho=0$ est.)")
    ax.plot(GRID, sc.scf_s(ip2_f, GRID, 0.0), lw=2.0, color="#1f4e79", label=r"SCF $\rho=0$ (indep. prior)")
    ax.plot(GRID, sc.scf_s(ip2_f, GRID, rh2), lw=2.2, color="#c0504d", label=rf"SCF $\hat\rho={rh2:.3f}$ (coupled)")
    ax.set_xlabel(r"$\phi$")
    ax.set_ylabel(r"expected $s$")
    ax.set_title("Unit 2, Item 3 ($s$ channel): slice vs SCF", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc="best")

    # Panel (b): Unit 1, Item 1 (or max S_r shift item), S_r curves
    rh1, items1_f, items1_0 = cache[1]
    u1_rows = [r for r in rows if r["unit"] == "Unit1"]
    best_u1_idx = int(np.argmax([r["rms_formula_scf0_vs_scfhat_r"] for r in u1_rows]))
    ip1_f, ip1_0 = items1_f[best_u1_idx], items1_0[best_u1_idx]
    ax = axes[0, 1]
    ax.plot(GRID, slice_r(ip1_f, GRID, -1.0), ls="--", lw=1.1, color="#74a9cf", label=r"slice $\phi=-1$ (no $\rho$)")
    ax.plot(GRID, slice_r(ip1_f, GRID, 1.0), ls="--", lw=1.1, color="#2b8cbe", label=r"slice $\phi=+1$ (no $\rho$)")
    ax.plot(GRID, slice_r(ip1_f, GRID, 0.0), lw=2.2, color="#1b7837", label=r"slice $\phi=0$ ($\rho$-free params)")
    ax.plot(GRID, slice_r(ip1_0, GRID, 0.0), ls=":", lw=2.0, color="#111111", label=r"slice $\phi=0$ ($\rho=0$ est.)")
    ax.plot(GRID, sc.scf_r(ip1_f, GRID, 0.0), lw=2.0, color="#1f4e79", label=r"SCF $\rho=0$ (indep. prior)")
    ax.plot(GRID, sc.scf_r(ip1_f, GRID, rh1), lw=2.2, color="#c0504d", label=rf"SCF $\hat\rho={rh1:.3f}$ (coupled)")
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel(r"expected $r$")
    ax.set_title(f"Unit 1, Item {best_u1_idx + 1} ($r$ channel): slice vs SCF", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc="best")

    # Panel (c): 2D pure item surface for Unit 2 Item 3 (zero rho!)
    ax = axes[1, 0]
    g2 = np.linspace(-3.0, 3.0, 61)
    PH, TH = np.meshgrid(g2, g2)
    Z = sc.state_probs(ip2_f, PH.ravel(), TH.ravel()) @ ip2_f.s_vals
    Z = Z.reshape(PH.shape)
    cs = ax.contourf(PH, TH, Z, levels=14, cmap="YlGnBu")
    fig.colorbar(cs, ax=ax, shrink=0.88, label=r"$E[s \mid \phi, \theta]$")
    ax.axhline(0.0, color="white", lw=1.4, ls="--", label=r"slice $\theta=0$")
    ax.plot(g2, rh2 * g2, color="#c0504d", lw=1.6, label=rf"$E[\theta\mid\phi]=\hat\rho\phi$")
    ax.set_xlabel(r"$\phi$")
    ax.set_ylabel(r"$\theta$")
    ax.set_title(r"Unit 2, Item 3: 2D surface $E[s\mid\phi,\theta]$ (no $\rho$ in surface)", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    # Panel (d): Formula-layer rho effect vs Estimation-layer rho effect across all items
    ax = axes[1, 1]
    labels = [
        "Unit 1\n($s$)", "Unit 1\n($r$)",
        "Unit 2\n($s$)", "Unit 2\n($r$)",
    ]
    u1_r = [r for r in rows if r["unit"] == "Unit1"]
    u2_r = [r for r in rows if r["unit"] == "Unit2"]
    est_means = [
        np.mean([r["rms_est_slice0_s"] for r in u1_r]),
        np.mean([r["rms_est_slice0_r"] for r in u1_r]),
        np.mean([r["rms_est_slice0_s"] for r in u2_r]),
        np.mean([r["rms_est_slice0_r"] for r in u2_r]),
    ]
    form_means = [
        np.mean([r["rms_formula_scf0_vs_scfhat_s"] for r in u1_r]),
        np.mean([r["rms_formula_scf0_vs_scfhat_r"] for r in u1_r]),
        np.mean([r["rms_formula_scf0_vs_scfhat_s"] for r in u2_r]),
        np.mean([r["rms_formula_scf0_vs_scfhat_r"] for r in u2_r]),
    ]
    x = np.arange(len(labels))
    w = 0.34
    ax.bar(x - w / 2, form_means, width=w, color="#c0504d", label=r"Formula layer: SCF($\hat\rho$) vs SCF($0$)")
    ax.bar(x + w / 2, est_means, width=w, color="#4f81bd", label=r"Estimation layer: $\hat\rho$ vs $\rho=0$ params")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("mean RMS difference across items")
    ax.set_title("Where does $\\rho$ affect the curve?", fontsize=10)
    ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    out_fig = os.path.join(FIG, "fig5_rho_free_item_curves.png")
    fig.savefig(out_fig, dpi=170)
    plt.close(fig)
    print(f"Wrote {out_fig}")


if __name__ == "__main__":
    main()
