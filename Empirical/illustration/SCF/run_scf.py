"""Effect of the latent correlation rho on the Subcategory Characteristic Functions.

Reads the fitted empirical SCRM item parameters of Test Unit 1 and Test Unit 2,
rebuilds the SCFs of the manuscript definition under an explicit rho, and
quantifies what changing rho does to the curves.

Outputs go to new-results/SCFs_rho/output/{tables,figs}.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import scf_core as sc  # noqa: E402

ROOT = "new-results/Empirical_rerun"
OUT = "new-results/SCFs_rho/output"
TAB = os.path.join(OUT, "tables")
FIG = os.path.join(OUT, "figs")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

PHI = np.linspace(-3.5, 3.5, 141)
RHO_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def rho_hat(unit: int) -> float:
    j = json.load(open(f"{ROOT}/data/empirical/truth_Unit{unit}.json"))
    return float(j["models"]["SCRM"]["rho"])


def crossing(phi: np.ndarray, ss: np.ndarray, level: float):
    """First phi where ss crosses `level`, by linear interpolation."""
    d = ss - level
    idx = np.where(np.sign(d[:-1]) * np.sign(d[1:]) <= 0)[0]
    if idx.size == 0:
        return np.nan
    i = int(idx[0])
    x0, x1 = phi[i], phi[i + 1]
    y0, y1 = d[i], d[i + 1]
    if y1 == y0:
        return float(x0)
    return float(x0 - y0 * (x1 - x0) / (y1 - y0))


def main() -> None:
    rows_check, rows_effect, rows_decomp, rows_curve, rows_leak = [], [], [], [], []
    rows_sens = []
    curves = {}

    for unit in (1, 2):
        items = sc.build_items(unit, ROOT)
        resp = sc.load_responses(unit)
        rh = rho_hat(unit)
        meta = json.load(open(f"{ROOT}/data/empirical/truth_Unit{unit}.json"))
        m_val = int(meta["m_design"][0])

        # ---- 1. marginal check: is the stored vector unpacked correctly? ----
        for ip in items:
            obs = np.bincount(resp[:, ip.item], minlength=len(ip.states)).astype(float)
            obs /= obs.sum()
            pred = sc.marginal_state_probs(ip, rh)
            rows_check.append({
                "unit": f"Unit{unit}",
                "item": ip.item + 1,
                "n_states": len(ip.states),
                "max_abs_diff": float(np.abs(obs - pred).max()),
                "mean_abs_diff": float(np.abs(obs - pred).mean()),
                "corr_obs_pred": float(np.corrcoef(obs, pred)[0, 1]),
            })

        # ---- 2. curves under rho = 0 and rho = rho_hat, plus decomposition ----
        for ip in items:
            s0 = sc.scf_s(ip, PHI, 0.0)
            sh = sc.scf_s(ip, PHI, rh)
            shift = sc.scf_s_mean_shift_only(ip, PHI, rh)

            span0 = float(s0.max() - s0.min())
            spanh = float(sh.max() - sh.min())
            coup = sh - s0
            rms_coup = float(np.sqrt(np.mean(coup ** 2)))
            max_coup = float(np.abs(coup).max())
            shape_corr = float(np.corrcoef(s0, sh)[0, 1])

            c0 = crossing(PHI, s0, float(m_val))
            ch = crossing(PHI, sh, float(m_val))

            rows_effect.append({
                "unit": f"Unit{unit}",
                "item": ip.item + 1,
                "rho_hat": rh,
                "span_rho0": span0,
                "span_rhohat": spanh,
                "span_ratio": (spanh / span0) if span0 > 1e-9 else np.nan,
                "span_abs_change": spanh - span0,
                "rms_coupling": rms_coup,
                "max_abs_coupling": max_coup,
                "coupling_share": (rms_coup / span0) if span0 > 1e-9 else np.nan,
                "shape_corr_rho0_vs_rhohat": shape_corr,
                "cross_phi_rho0": c0,
                "cross_phi_rhohat": ch,
                "cross_shift": (ch - c0) if np.isfinite(c0) and np.isfinite(ch) else np.nan,
            })

            rows_decomp.append({
                "unit": f"Unit{unit}",
                "item": ip.item + 1,
                "rms_mean_shift": float(np.sqrt(np.mean((shift - s0) ** 2))),
                "rms_variance_compression": float(np.sqrt(np.mean((sh - shift) ** 2))),
                "rms_total": rms_coup,
            })

            A_u, R_u = ip.loadings()
            rows_leak.append({
                "unit": f"Unit{unit}",
                "item": ip.item + 1,
                "rho_hat": rh,
                "theta_loading_span": float(R_u.max() - R_u.min()),
                "s_loading_span": float(A_u.max() - A_u.min()),
                "rms_coupling": rms_coup,
                "span_rho0": span0,
            })

            for tag, rv in (("rho0", 0.0), ("rhohat", rh), ("rho06", 0.6)):
                ss = sc.scf_s(ip, PHI, rv)
                sr = sc.scf_r(ip, PHI, rv)
                for a, b, c in zip(PHI, ss, sr):
                    rows_curve.append({
                        "unit": f"Unit{unit}", "item": ip.item + 1, "rho_tag": tag,
                        "rho": rv, "phi_or_theta": float(a),
                        "S_s": float(b), "S_r": float(c),
                    })

        # ---- 3. sensitivity of the aggregate to rho ----
        for rv in RHO_GRID:
            spans0, spansr, rs, mx = [], [], [], []
            for ip in items:
                s0 = sc.scf_s(ip, PHI, 0.0)
                sr = sc.scf_s(ip, PHI, rv)
                sp0 = float(s0.max() - s0.min())
                spr = float(sr.max() - sr.min())
                spans0.append(sp0)
                spansr.append(spr)
                rs.append(float(np.sqrt(np.mean((sr - s0) ** 2))))
                mx.append(float(np.abs(sr - s0).max()))
            rows_sens.append({
                "unit": f"Unit{unit}", "rho": rv,
                "mean_span_rho0": float(np.mean(spans0)),
                "mean_span_at_rho": float(np.mean(spansr)),
                "mean_span_ratio": float(np.mean(np.array(spansr) / np.array(spans0))),
                "mean_rms_coupling": float(np.mean(rs)),
                "mean_max_abs_coupling": float(np.mean(mx)),
            })

        curves[unit] = items

    _write(rows_check, "scf_marginal_check.csv")
    _write(rows_effect, "scf_rho_effect.csv")
    _write(rows_decomp, "scf_rho_decomposition.csv")
    _write(rows_leak, "scf_leakage_vs_theta_loading.csv")
    _write(rows_sens, "scf_rho_sensitivity.csv")
    _write(rows_curve, "scf_curve_grid.csv")

    _plots(curves, rho_hat(1), rho_hat(2), rows_effect, rows_leak, rows_sens)
    _console(rows_check, rows_effect, rows_sens)


def _write(rows, name):
    import csv
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(os.path.join(TAB, name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _console(rows_check, rows_effect, rows_sens):
    import statistics as st
    print("== marginal check (unpacking) ==")
    print("  max over items of max_abs_diff:",
          max(r["max_abs_diff"] for r in rows_check))
    print("  min over items of corr_obs_pred:",
          min(r["corr_obs_pred"] for r in rows_check))
    print("== rho effect, per unit ==")
    for u in ("Unit1", "Unit2"):
        rr = [r for r in rows_effect if r["unit"] == u]
        print(f"  {u}: median span_ratio={st.median([r['span_ratio'] for r in rr]):.4f}",
              f"median coupling_share={st.median([r['coupling_share'] for r in rr]):.4f}",
              f"median shape_corr={st.median([r['shape_corr_rho0_vs_rhohat'] for r in rr]):.4f}",
              f"n_cross_shift={(sum(1 for r in rr if np.isfinite(r['cross_shift']))) }")
    print("== sensitivity ==")
    for r in rows_sens:
        print(f"  {r['unit']} rho={r['rho']:.1f} span_ratio={r['mean_span_ratio']:.4f} "
              f"mean_rms_coupling={r['mean_rms_coupling']:.4f}")


def _plots(items_by_unit, rh1, rh2, rows_effect, rows_leak, rows_sens):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ---- figure 1: decomposition for one representative item per unit ----
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    for row, (unit, rh) in enumerate(((1, rh1), (2, rh2))):
        ip = items_by_unit[unit][0]
        s0 = sc.scf_s(ip, PHI, 0.0)
        sh = sc.scf_s(ip, PHI, rh)
        r0 = sc.scf_r(ip, PHI, 0.0)
        rh_c = sc.scf_r(ip, PHI, rh)

        ax = axes[row, 0]
        ax.plot(PHI, s0, lw=2.0, color="#1f4e79", label=r"$\rho=0$ (channel pure)")
        ax.plot(PHI, sh, lw=2.0, color="#c0504d", label=rf"$\rho=\hat\rho={rh:.3f}$")
        ax.fill_between(PHI, s0, sh, color="#c0504d", alpha=0.15)
        ax.set_xlabel(r"$\phi$  (general selection tendency)")
        ax.set_ylabel(r"$S_s(\phi)$  expected number selected")
        ax.set_title(f"Unit {unit}, item 1: $S_s$", fontsize=10)
        ax.legend(frameon=False, fontsize=8)

        ax = axes[row, 1]
        ax.plot(PHI, r0, lw=2.0, color="#1f4e79", label=r"$\rho=0$")
        ax.plot(PHI, rh_c, lw=2.0, color="#c0504d", label=rf"$\rho=\hat\rho={rh:.3f}$")
        ax.fill_between(PHI, r0, rh_c, color="#c0504d", alpha=0.15)
        ax.set_xlabel(r"$\theta$  (correct selection ability)")
        ax.set_ylabel(r"$S_r(\theta)$  expected relative correctness")
        ax.set_title(f"Unit {unit}, item 1: $S_r$", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_scf_decomposition.png"), dpi=170)
    plt.close(fig)

    # ---- figure 2: all items, rho = 0 versus rho = rho_hat ----
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    for row, (unit, rh) in enumerate(((1, rh1), (2, rh2))):
        for col, (rv, lab) in enumerate(((0.0, r"$\rho=0$"), (rh, rf"$\rho=\hat\rho={rh:.3f}$"))):
            ax = axes[row, col]
            for ip in items_by_unit[unit]:
                ax.plot(PHI, sc.scf_s(ip, PHI, rv), lw=1.0, alpha=0.7)
            ax.set_xlabel(r"$\phi$")
            ax.set_ylabel(r"$S_s(\phi)$")
            ax.set_title(f"Unit {unit}, all items, {lab}", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_scf_all_items.png"), dpi=170)
    plt.close(fig)

    # ---- figure 3: sensitivity to rho ----
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9))
    for unit, col in (("Unit1", "#1f4e79"), ("Unit2", "#c0504d")):
        rr = [r for r in rows_sens if r["unit"] == unit]
        xs = [r["rho"] for r in rr]
        axes[0].plot(xs, [r["mean_span_ratio"] for r in rr], marker="o", color=col, label=unit)
        axes[1].plot(xs, [r["mean_rms_coupling"] for r in rr], marker="o", color=col, label=unit)
    axes[0].axhline(1.0, ls=":", color="k", lw=0.9)
    axes[0].set_xlabel(r"$\rho$")
    axes[0].set_ylabel("mean span at rho / span at rho = 0")
    axes[0].set_title("Curve range inflation", fontsize=10)
    axes[0].legend(frameon=False)
    axes[1].set_xlabel(r"$\rho$")
    axes[1].set_ylabel("mean RMS of the rho contribution")
    axes[1].set_title("Absolute size of the rho term", fontsize=10)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_rho_sensitivity.png"), dpi=170)
    plt.close(fig)

    # ---- figure 4: leakage tracked by the item's own theta loading ----
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for unit, col, mk in (("Unit1", "#1f4e79", "o"), ("Unit2", "#c0504d", "s")):
        rr = [r for r in rows_leak if r["unit"] == unit]
        ax.scatter([r["theta_loading_span"] for r in rr],
                   [r["rms_coupling"] for r in rr],
                   s=34, color=col, marker=mk, label=unit, alpha=0.85)
    ax.set_xlabel("item span of the theta loading block")
    ax.set_ylabel("RMS of the rho contribution to $S_s$")
    ax.set_title("rho leakage scales with the other channel", fontsize=10)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_leakage_vs_theta_span.png"), dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
