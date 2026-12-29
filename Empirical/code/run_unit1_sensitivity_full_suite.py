#!/usr/bin/env python
"""Complete Unit 1 distributional sensitivity suite (N=889 calibration + N=917 back-scoring).

Runs and saves all analyses needed for Table 7 (5-model relative & absolute fit
on Unit 1 Sensitivity N=889) and Figure 13 panels (a), (b), (c):
  (a) Recalibrated SCRM item parameters (lambda_s, zeta_r, tau_u) with
      Unit 1 Full (N=917) and Unit 2 Full (N=917) item means overlaid.
  (b) Fixed-item back-scored latent channels for all N=917 examinees
      (s-channel projection, r-channel projection, joint (phi, theta) density),
      distinguishing the 889 main-sample examinees from the 28 all-14 s=1 examinees.
  (c) Recalibrated SCRM test information for Unit 1 Sensitivity (N=889)
      using the exact 4-column layout, colormaps, levels, and y-limits of Figure 12.

All outputs are written strictly under:
  new-results/Empirical_rerun/output_s1_sensitivity/
"""

from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import chi2, gaussian_kde

BASE_DIR = Path(".")
PKG_DIR = BASE_DIR / "new-results" / "scrm_pkg"
DATA_DIR = BASE_DIR / "results" / "raw" / "E" / "data"
FIT_ROOT = BASE_DIR / "results" / "raw" / "E" / "model_fit_compare"
WORKBOOK_DATA = BASE_DIR / "results" / "ana" / "E" / "workbook_data"
OUT_DIR = BASE_DIR / "new-results" / "Empirical_rerun" / "output_s1_sensitivity"
PREV_DIR = OUT_DIR / "fig_previews"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PREV_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PKG_DIR))

from estimators.scrm_r.fit import _em_loop_cached, _fixed_gh_prior_weights
from estimators.scrm_r.fit_ar import fit_scrm_r_ar
from estimators.scrm_h.fit_ar import fit_scrm_h
from estimators.scrm_r.fit_linear import fit_scrm_linear
from estimators.scrm_r.fit_nrm2d import fit_nrm2d_unrestricted
from estimators.scrm_r.models_nrm2d import NRM2D_UnrestrictedSpec
from estimators.scrm_r.reparam import FreeMap
from estimators.scrm_r.quadrature import ghnodes_2d
from estimators.scrm_r import fisher as fisher_r
from estimators.scrm_h import fisher as fisher_h

K_COARSE = 11
K_FINE = 31


class NRM1DInGrid(NRM2D_UnrestrictedSpec):
    """Exact 1D-NRM on the K=31 grid (identical to 35_cross_family_same_grid.py)."""

    name = "1D-NRM-ingrid"

    def n_free(self) -> int:
        return 2 * (self.S - 1)

    def build_freemap(self) -> FreeMap:
        S = self.S
        b_mem = np.arange(0, S - 1, dtype=np.int64)
        a1_mem = np.arange(S, 2 * S - 1, dtype=np.int64)
        a2_all = np.arange(2 * S, 3 * S, dtype=np.int64)
        free_idx = np.concatenate([b_mem, a1_mem])
        return FreeMap(
            n_full=self.n_params,
            free_idx=free_idx,
            fixed_idx=a2_all,
            fixed_val=np.zeros(a2_all.size, dtype=np.float64),
            sumzero=[(b_mem, S - 1), (a1_mem, 2 * S - 1)],
        )


def load_unit(unit: str) -> dict:
    d = DATA_DIR / unit
    resp_df = pd.read_csv(d / "response_category_scrm_scrm-h_nrm.csv")
    meta_df = pd.read_csv(d / "item_metadata.csv")
    cmap_df = pd.read_csv(d / "category_map.csv")
    s_df = pd.read_csv(d / "response_total_selected_s.csv")
    h_df = pd.read_csv(d / "response_correct_selected_h.csv")
    r_df = pd.read_csv(d / "response_relative_correct_r.csv")

    resp = resp_df.to_numpy(dtype=np.int64)
    if resp.min() == 1:
        resp -= 1
    m_d = meta_df["n_correct_options"].to_numpy(dtype=np.int64).tolist()
    n_d = meta_df["n_options"].to_numpy(dtype=np.int64).tolist()

    states, s_lists, r_lists = [], [], []
    for col in list(resp_df.columns):
        sub = cmap_df[cmap_df["item"] == col].sort_values("category_0based")
        states.append([(int(row["s"]), int(row["h"])) for _, row in sub.iterrows()])
        s_lists.append(sub["s"].to_numpy(dtype=np.float64))
        r_lists.append(sub["r"].to_numpy(dtype=np.float64))

    s_mat = s_df.to_numpy(dtype=np.int64)
    h_mat = h_df.to_numpy(dtype=np.int64)
    r_mat = r_df.to_numpy(dtype=np.int64)
    return dict(
        unit=unit,
        resp=resp,
        m_d=m_d,
        n_d=n_d,
        states=states,
        s_lists=s_lists,
        r_lists=r_lists,
        items=list(resp_df.columns),
        s_mat=s_mat,
        h_mat=h_mat,
        r_mat=r_mat,
        s1_count=(s_mat == 1).sum(axis=1),
        mean_keys=float(meta_df["n_correct_options"].mean()),
    )


def grid_2d(rho: float, K_nodes: int = K_FINE):
    (th0, th1), base_w = ghnodes_2d(cov=0.0, K=K_nodes)
    w = _fixed_gh_prior_weights(base_w, th0, th1, float(rho))
    return (th0, th1), w


def probs_from_full_beta(specs, betas, th0, th1):
    out = []
    for sp, beta in zip(specs, betas):
        b = sp.build_design(th0, th1)
        eta = b.offset + b.X @ np.asarray(beta, dtype=np.float64)
        eta = eta - eta.max(axis=1, keepdims=True)
        pr = np.exp(eta)
        pr /= pr.sum(axis=1, keepdims=True)
        out.append(pr)
    return out


def probs_from_nrm2d(specs, betas, th0, th1):
    out = []
    for sp, beta in zip(specs, betas):
        u = np.asarray(beta, dtype=np.float64)
        S = sp.S
        b, a1, a2 = u[:S], u[S : 2 * S], u[2 * S : 3 * S]
        eta = b[None, :] + th0[:, None] * a1[None, :] + th1[:, None] * a2[None, :]
        eta = eta - eta.max(axis=1, keepdims=True)
        pr = np.exp(eta)
        pr /= pr.sum(axis=1, keepdims=True)
        out.append(pr)
    return out


def abs_fit(resp, probs_list, w, s_lists, r_lists, items, states):
    P, N = resp.shape
    z_all, err_all, worst = [], [], []
    for i in range(N):
        S = probs_list[i].shape[1]
        cnt = np.bincount(resp[:, i], minlength=S).astype(np.float64)
        p_obs = cnt / P
        pi_hat = w @ probs_list[i]
        se = np.sqrt(np.maximum(pi_hat * (1.0 - pi_hat) / P, 1e-12))
        z = (p_obs - pi_hat) / se
        z_all.append(z)
        err_all.append(np.abs(p_obs - pi_hat))
        k = int(np.argmax(np.abs(z)))
        worst.append(
            {
                "item": items[i],
                "state": f"({states[i][k][0]},{states[i][k][1]})",
                "obs": round(float(p_obs[k]), 4),
                "mod": round(float(pi_hat[k]), 4),
                "z": round(float(z[k]), 2),
            }
        )
    z_flat = np.concatenate(z_all)
    err_flat = np.concatenate(err_all)
    worst = sorted(worst, key=lambda d: -abs(d["z"]))[:3]

    S_obs = np.column_stack([s_lists[i][resp[:, i]] for i in range(N)])
    R_obs = np.column_stack([r_lists[i][resp[:, i]] for i in range(N)])
    mu_s = np.array([float(w @ (probs_list[i] @ s_lists[i])) for i in range(N)])
    mu_r = np.array([float(w @ (probs_list[i] @ r_lists[i])) for i in range(N)])
    var_s = np.array([float(w @ (probs_list[i] @ (s_lists[i] ** 2))) - mu_s[i] ** 2 for i in range(N)])
    var_r = np.array([float(w @ (probs_list[i] @ (r_lists[i] ** 2))) - mu_r[i] ** 2 for i in range(N)])
    Es_q = np.column_stack([probs_list[i] @ s_lists[i] for i in range(N)])
    Er_q = np.column_stack([probs_list[i] @ r_lists[i] for i in range(N)])

    def mod_cor(Ei, Ej, mu_i, mu_j, vm):
        return float(np.sum(w * (Ei - mu_i) * (Ej - mu_j))) / np.sqrt(max(vm, 1e-12))

    res_ss, res_rr, res_sr = [], [], []
    for i in range(N):
        for j in range(i + 1, N):
            res_ss.append(
                float(np.corrcoef(S_obs[:, i], S_obs[:, j])[0, 1])
                - mod_cor(Es_q[:, i], Es_q[:, j], mu_s[i], mu_s[j], var_s[i] * var_s[j])
            )
            res_rr.append(
                float(np.corrcoef(R_obs[:, i], R_obs[:, j])[0, 1])
                - mod_cor(Er_q[:, i], Er_q[:, j], mu_r[i], mu_r[j], var_r[i] * var_r[j])
            )
            res_sr.append(
                float(np.corrcoef(S_obs[:, i], R_obs[:, j])[0, 1])
                - mod_cor(Es_q[:, i], Er_q[:, j], mu_s[i], mu_r[j], var_s[i] * var_r[j])
            )
            res_sr.append(
                float(np.corrcoef(S_obs[:, j], R_obs[:, i])[0, 1])
                - mod_cor(Es_q[:, j], Er_q[:, i], mu_s[j], mu_r[i], var_s[j] * var_r[i])
            )

    res_ss, res_rr, res_sr = np.array(res_ss), np.array(res_rr), np.array(res_sr)
    allres = np.concatenate([res_ss, res_rr, res_sr])
    worst_str = "; ".join(f"{d['item']}{d['state']} z={d['z']:+.2f}({d['obs']:.3f}/{d['mod']:.3f})" for d in worst)
    return {
        "cat_mae_x1e3": round(float(err_flat.mean()) * 1000.0, 2),
        "cat_max_abs_z": round(float(np.abs(z_flat).max()), 2),
        "cat_pct_z_gt2": round(float((np.abs(z_flat) > 2).mean()) * 100.0, 1),
        "SRMSR_ss": round(float(np.sqrt(np.mean(res_ss ** 2))), 4),
        "SRMSR_rr": round(float(np.sqrt(np.mean(res_rr ** 2))), 4),
        "SRMSR_sr": round(float(np.sqrt(np.mean(res_sr ** 2))), 4),
        "SRMSR_joint": round(float(np.sqrt(np.mean(allres ** 2))), 4),
        "worst_cats": worst_str,
    }


def fit_1d_nrm_ingrid(resp, m_d, n_d, states, K_nodes: int = K_FINE):
    P, N = resp.shape
    specs = [NRM1DInGrid(int(m_d[i]), int(n_d[i]), states[i]) for i in range(N)]
    params = []
    for i, sp in enumerate(specs):
        beta = sp.init_param(resp[:, i])
        beta[2 * sp.S :] = 0.0
        params.append(beta)
    params, ll, _, _, tech = _em_loop_cached(
        specs,
        params,
        resp,
        K_nodes,
        max_iter=400,
        protect_iter=0,
        tol_nll=1e-7,
        tol_change=1e-3,
        mstep_maxiter=200,
        verbose=False,
        accelerate="ramsay",
        accel_min_iter=15,
        cov=0.0,
        est_cov=False,
        stable_iter=1,
        require_both_criteria=False,
        stable_min_hits=1,
        parameter_change_only=True,
    )
    q = int(sum(sp.n_free() for sp in specs))
    neg2ll = float(-2.0 * ll)
    return {
        "specs": specs,
        "params": params,
        "modelfit": {
            "LogLik": float(ll),
            "-2LL": neg2ll,
            "AIC": neg2ll + 2.0 * q,
            "BIC": neg2ll + q * float(np.log(P)),
            "CAIC": neg2ll + q * (float(np.log(P)) + 1.0),
            "param_count": q,
            "converged": bool(tech.get("converged")),
            "stop_reason": str(tech.get("stop_reason")),
        },
    }


def score_fixed_items(specs, params, rho, resp_all, K_nodes: int = K_FINE):
    (th0, th1), w = grid_2d(rho, K_nodes=K_nodes)
    probs = probs_from_full_beta(specs, params, th0, th1)
    P, N = resp_all.shape
    Q = w.size
    log_lik = np.zeros((Q, P), dtype=np.float64)
    for i in range(N):
        pr = np.maximum(probs[i], 1e-300)
        log_lik += np.log(pr[:, resp_all[:, i]])
    log_joint = log_lik + np.log(np.maximum(w, 1e-300))[:, None]
    person_ll = logsumexp(log_joint, axis=0)
    post = np.exp(log_joint - person_ll[None, :])
    phi_eap = np.sum(post * th0[:, None], axis=0)
    theta_eap = np.sum(post * th1[:, None], axis=0)
    phi_sd = np.sqrt(np.maximum(np.sum(post * (th0[:, None] - phi_eap[None, :]) ** 2, axis=0), 0.0))
    theta_sd = np.sqrt(np.maximum(np.sum(post * (th1[:, None] - theta_eap[None, :]) ** 2, axis=0), 0.0))
    return phi_eap, theta_eap, phi_sd, theta_sd, person_ll


def partial_corr(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    X = np.column_stack([np.ones_like(z), z])
    rx = x - X @ np.linalg.lstsq(X, x, rcond=None)[0]
    ry = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])


def compute_information_surface(specs, params, model_name: str, label: str, rho: float):
    fisher = fisher_r if model_name == "SCRM" else fisher_h
    phi, theta, _, _ = fisher.make_latent_grid(border=(-4.0, 4.0), K=61)
    raw = fisher.test_fisher(specs, params, phi, theta)
    I_pp = raw["I_gg"]
    I_pt = raw["I_gt"]
    I_tt = raw["I_tt"]
    eps = 1e-12
    I_phi_joint = I_pp - I_pt ** 2 / np.maximum(I_tt, eps)
    I_theta_joint = I_tt - I_pt ** 2 / np.maximum(I_pp, eps)
    kappa = np.abs(I_pt) / np.sqrt(np.maximum(I_pp * I_tt, eps))
    det_I = I_pp * I_tt - I_pt ** 2
    df = pd.DataFrame(
        {
            "label": label,
            "model": model_name,
            "phi": phi,
            "theta": theta,
            "I_phi_phi": I_pp,
            "I_phi_theta": I_pt,
            "I_theta_theta": I_tt,
            "I_phi_joint": I_phi_joint,
            "I_theta_joint": I_theta_joint,
            "SE_phi": 1.0 / np.sqrt(np.maximum(I_phi_joint, eps)),
            "SE_theta": 1.0 / np.sqrt(np.maximum(I_theta_joint, eps)),
            "kappa_I": kappa,
            "det_I": det_I,
        }
    )
    central = df[(df["phi"].abs() <= 2.0) & (df["theta"].abs() <= 2.0)]
    origin = df.iloc[(df["phi"].abs() + df["theta"].abs()).argmin()]
    th0_slice = df[np.isclose(df["theta"], 0.0)].sort_values("phi")
    ph0_slice = df[np.isclose(df["phi"], 0.0)].sort_values("theta")
    idx_peak_phi = th0_slice["I_phi_joint"].idxmax()
    idx_peak_th = ph0_slice["I_theta_joint"].idxmax()
    summary = {
        "label": label,
        "model": model_name,
        "rho_hat": float(rho),
        "origin_I_phi_joint": float(origin["I_phi_joint"]),
        "origin_I_theta_joint": float(origin["I_theta_joint"]),
        "origin_SE_phi": float(origin["SE_phi"]),
        "origin_SE_theta": float(origin["SE_theta"]),
        "origin_kappa_I": float(origin["kappa_I"]),
        "origin_det_I": float(origin["det_I"]),
        "central_mean_I_phi_joint": float(central["I_phi_joint"].mean()),
        "central_mean_I_theta_joint": float(central["I_theta_joint"].mean()),
        "central_mean_SE_phi": float(central["SE_phi"].mean()),
        "central_mean_SE_theta": float(central["SE_theta"].mean()),
        "central_mean_kappa_I": float(central["kappa_I"].mean()),
        "central_mean_det_I": float(central["det_I"].mean()),
        "slice_peak_I_phi_joint": float(th0_slice.loc[idx_peak_phi, "I_phi_joint"]),
        "slice_peak_phi_at": float(th0_slice.loc[idx_peak_phi, "phi"]),
        "slice_min_SE_phi": float(th0_slice["SE_phi"].min()),
        "slice_peak_I_theta_joint": float(ph0_slice.loc[idx_peak_th, "I_theta_joint"]),
        "slice_peak_theta_at": float(ph0_slice.loc[idx_peak_th, "theta"]),
        "slice_min_SE_theta": float(ph0_slice["SE_theta"].min()),
        "grid_max_det_I": float(df["det_I"].max()),
        "central_max_det_I": float(central["det_I"].max()),
    }
    return df, summary


def setup_mpl() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "axes.linewidth": 0.85,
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


def style_axes(ax) -> None:
    ax.set_facecolor("white")
    ax.grid(False)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("black")
        ax.spines[side].set_linewidth(0.85)
    ax.tick_params(colors="black", labelsize=8.0, length=3.0, width=0.7)


def channel_mean_sequence(specs, params, channel: str) -> tuple[list[np.ndarray], np.ndarray]:
    seqs = []
    for sp, beta in zip(specs, params):
        sl = {"lambda": sp.A_slice, "zeta": sp.R_slice, "tau": sp.b_slice}[channel]
        seqs.append(np.asarray(beta[sl], dtype=float))
    max_len = max(len(s) for s in seqs)
    padded = np.full((len(seqs), max_len), np.nan)
    for idx, s in enumerate(seqs):
        padded[idx, : len(s)] = s
    return seqs, np.nanmean(padded, axis=0)


def make_figure13(
    fit_u1_full: dict,
    fit_u1_889: dict,
    fit_u2_full: dict,
    bs_df: pd.DataFrame,
    mean_keys_u1: float,
    info_u1_889: pd.DataFrame,
    fig12_info_lim: tuple[float, float],
    fig12_se_lim: tuple[float, float],
    use_rho0_for_b: bool = False,
    suffix: str = "",
) -> Path:
    setup_mpl()

    fig = plt.figure(figsize=(10.2, 9.35))
    outer = GridSpec(
        3,
        1,
        figure=fig,
        height_ratios=[1.0, 1.15, 1.12],
        hspace=0.38,
        left=0.06,
        right=0.985,
        top=0.955,
        bottom=0.065,
    )

    # =========================================================================
    # PANEL (a): Recalibrated SCRM item parameters (Figure 8 grammar, 3 cols)
    # =========================================================================
    gs_a = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.25)
    axes_a = [fig.add_subplot(gs_a[0, c]) for c in range(3)]
    cols_a = (
        ("lambda", r"Ordered $s$ level position", r"$\lambda_s$"),
        ("zeta", r"Ordered $r$ level position", r"$\zeta_r$"),
        ("tau", "State position", r"$\tau_u$"),
    )
    col_u1full = "0.45"
    col_u2full = "#2B6CB0"

    for c, (channel, xlabel, title) in enumerate(cols_a):
        ax = axes_a[c]
        seqs_889, mean_889 = channel_mean_sequence(fit_u1_889["specs"], fit_u1_889["params"], channel)
        _, mean_u1f = channel_mean_sequence(fit_u1_full["specs"], fit_u1_full["params"], channel)
        _, mean_u2f = channel_mean_sequence(fit_u2_full["specs"], fit_u2_full["params"], channel)

        for seq in seqs_889:
            ax.plot(np.arange(1, len(seq) + 1), seq, color="0.72", lw=1.0, alpha=0.85, zorder=1)
        ax.plot(
            np.arange(1, len(mean_u1f) + 1),
            mean_u1f,
            color=col_u1full,
            ls="--",
            lw=1.45,
            marker="s",
            ms=3.0,
            zorder=2,
            label=r"Unit 1 Full ($N=917$) mean",
        )
        ax.plot(
            np.arange(1, len(mean_u2f) + 1),
            mean_u2f,
            color=col_u2full,
            ls="-.",
            lw=1.55,
            marker="^",
            ms=3.2,
            zorder=3,
            label=r"Unit 2 Full ($N=917$) mean",
        )
        ax.plot(
            np.arange(1, len(mean_889) + 1),
            mean_889,
            color="black",
            ls="-",
            lw=2.0,
            marker="o",
            ms=3.8,
            zorder=4,
            label=r"Unit 1 Sensitivity ($N=889$) mean",
        )
        ax.axhline(0.0, color="0.45", lw=0.75, ls=":", zorder=0)
        max_len = max(len(mean_889), len(mean_u1f), len(mean_u2f))
        ax.set_xlim(0.75, max_len + 0.25)
        ax.set_xticks(range(1, max_len + 1))
        ax.set_xlabel(xlabel, fontsize=8.5)
        ax.set_title(title, fontsize=9.8, pad=4.0)
        style_axes(ax)

    axes_a[0].legend(loc="lower right", fontsize=7.0, handlelength=2.2, borderpad=0.25, labelspacing=0.25)
    axes_a[0].text(
        -0.14,
        1.14,
        "(a)",
        transform=axes_a[0].transAxes,
        fontsize=10.5,
        fontweight="bold",
        va="bottom",
        ha="left",
    )

    # =========================================================================
    # PANEL (b): Fixed-item back-scored latent channels (Figure 11 grammar, 3 cols)
    # =========================================================================
    gs_b = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[1.0, 1.0, 1.04], wspace=0.28)
    m_out = (bs_df["s1_cnt_u1"] == 14).to_numpy()
    m_main = ~m_out

    phi_col = "phi_cal889_rho0" if use_rho0_for_b else "phi_cal889"
    th_col = "theta_cal889_rho0" if use_rho0_for_b else "theta_cal889"

    phi_all = bs_df[phi_col].to_numpy(dtype=float)
    th_all = bs_df[th_col].to_numpy(dtype=float)
    ms_all = bs_df["mean_s_u1"].to_numpy(dtype=float)
    mr_all = bs_df["mean_r_u1"].to_numpy(dtype=float)

    phi_lim = (-4.55, 3.15)
    th_lim = (-3.05, 2.45)
    col_out = "#C53030"

    # --- Col 0: phi vs mean_s with top marginal density of main 889 ---
    sub_b0 = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_b[0, 0], height_ratios=[0.27, 1.0], hspace=0.05)
    ax_b0_den = fig.add_subplot(sub_b0[0])
    ax_b0_sc = fig.add_subplot(sub_b0[1], sharex=ax_b0_den)

    xg = np.linspace(phi_lim[0], phi_lim[1], 300)
    yg_main = gaussian_kde(phi_all[m_main])(xg)
    ax_b0_den.fill_between(xg, 0, yg_main, color="0.80", alpha=0.85, lw=0)
    ax_b0_den.plot(xg, yg_main, color="black", lw=1.0)
    ax_b0_den.set_xlim(phi_lim)
    ax_b0_den.set_ylim(0, float(yg_main.max()) * 1.15)
    ax_b0_den.set_yticks([])
    ax_b0_den.tick_params(axis="x", bottom=False, labelbottom=False)
    for side in ("top", "right", "left"):
        ax_b0_den.spines[side].set_visible(False)
    ax_b0_den.spines["bottom"].set_linewidth(0.75)
    ax_b0_den.set_facecolor("white")
    ax_b0_den.set_title(r"$s$-channel projection", fontsize=9.5, pad=3.5)

    ax_b0_sc.scatter(
        phi_all[m_main],
        ms_all[m_main],
        s=10,
        facecolors="none",
        edgecolors="black",
        linewidths=0.4,
        alpha=0.48,
        zorder=2,
        label=r"Main sample ($n=889$)",
    )
    ax_b0_sc.scatter(
        phi_all[m_out],
        ms_all[m_out],
        s=20,
        marker="^",
        facecolors=col_out,
        edgecolors="white",
        linewidths=0.35,
        alpha=0.92,
        zorder=4,
        label=r"All-14 $s=1$ ($n=28$)",
    )
    ax_b0_sc.axhline(mean_keys_u1, color="0.45", lw=0.95, ls="--", zorder=3)
    style_axes(ax_b0_sc)
    ax_b0_sc.set_xlim(phi_lim)
    ax_b0_sc.set_ylim(0.85, 4.15)
    ax_b0_sc.set_yticks([1, 2, 3, 4])
    ax_b0_sc.set_ylabel(r"Mean selections $\bar s$", fontsize=8.5)
    ax_b0_sc.set_xlabel(r"$\hat\phi$", fontsize=9.5)
    ax_b0_sc.legend(loc="lower right", fontsize=7.0, handletextpad=0.3, borderpad=0.25)

    ax_b0_den.text(
        -0.14,
        1.18,
        "(b)",
        transform=ax_b0_den.transAxes,
        fontsize=10.5,
        fontweight="bold",
        va="bottom",
        ha="left",
    )

    # --- Col 1: theta vs mean_r with top marginal density of main 889 ---
    sub_b1 = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_b[0, 1], height_ratios=[0.27, 1.0], hspace=0.05)
    ax_b1_den = fig.add_subplot(sub_b1[0])
    ax_b1_sc = fig.add_subplot(sub_b1[1], sharex=ax_b1_den)

    xt = np.linspace(th_lim[0], th_lim[1], 300)
    yt_main = gaussian_kde(th_all[m_main])(xt)
    ax_b1_den.fill_between(xt, 0, yt_main, color="0.80", alpha=0.85, lw=0)
    ax_b1_den.plot(xt, yt_main, color="black", lw=1.0)
    ax_b1_den.set_xlim(th_lim)
    ax_b1_den.set_ylim(0, float(yt_main.max()) * 1.15)
    ax_b1_den.set_yticks([])
    ax_b1_den.tick_params(axis="x", bottom=False, labelbottom=False)
    for side in ("top", "right", "left"):
        ax_b1_den.spines[side].set_visible(False)
    ax_b1_den.spines["bottom"].set_linewidth(0.75)
    ax_b1_den.set_facecolor("white")
    ax_b1_den.set_title(r"$r$-channel projection", fontsize=9.5, pad=3.5)

    ax_b1_sc.scatter(
        th_all[m_main],
        mr_all[m_main],
        s=10,
        facecolors="none",
        edgecolors="black",
        linewidths=0.4,
        alpha=0.48,
        zorder=2,
    )
    ax_b1_sc.scatter(
        th_all[m_out],
        mr_all[m_out],
        s=20,
        marker="^",
        facecolors=col_out,
        edgecolors="white",
        linewidths=0.35,
        alpha=0.92,
        zorder=4,
    )
    style_axes(ax_b1_sc)
    ax_b1_sc.set_xlim(th_lim)
    ax_b1_sc.set_ylim(-0.35, 2.75)
    ax_b1_sc.set_yticks([0, 1, 2])
    ax_b1_sc.set_ylabel(r"Mean correctness $\bar r$", fontsize=8.5)
    ax_b1_sc.set_xlabel(r"$\hat\theta$", fontsize=9.5)

    # --- Col 2: Joint (phi, theta) density (main 889 KDE + 28 flagged examinees) ---
    ax_b2 = fig.add_subplot(gs_b[0, 2])
    kde2d = gaussian_kde(np.vstack([phi_all[m_main], th_all[m_main]]))
    gx = np.linspace(phi_lim[0], phi_lim[1], 140)
    gy = np.linspace(th_lim[0], th_lim[1], 140)
    XX, YY = np.meshgrid(gx, gy)
    ZZ = kde2d(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
    zmax = float(ZZ.max())
    levels_fill = np.array([0.04, 0.12, 0.24, 0.40, 0.58, 0.76, 0.90, 1.01]) * zmax
    levels_line = np.array([0.04, 0.12, 0.24, 0.40, 0.58, 0.76, 0.90]) * zmax

    ax_b2.scatter(phi_all[m_main], th_all[m_main], s=5.5, color="0.52", alpha=0.28, edgecolors="none", zorder=1)
    ax_b2.contourf(XX, YY, ZZ, levels=levels_fill, cmap="Greys", alpha=0.55, zorder=2)
    ax_b2.contour(XX, YY, ZZ, levels=levels_line, colors="black", linewidths=0.65, alpha=0.85, zorder=3)
    ax_b2.scatter(
        phi_all[m_out],
        th_all[m_out],
        s=20,
        marker="^",
        facecolors=col_out,
        edgecolors="white",
        linewidths=0.35,
        alpha=0.92,
        zorder=4,
    )
    ax_b2.axhline(0.0, color="0.55", lw=0.6, ls=":", zorder=1)
    ax_b2.axvline(0.0, color="0.55", lw=0.6, ls=":", zorder=1)
    style_axes(ax_b2)
    ax_b2.set_xlim(phi_lim)
    ax_b2.set_ylim(th_lim)
    ax_b2.set_ylabel(r"$\hat\theta$", fontsize=9.0, labelpad=1.0)
    ax_b2.set_xlabel(r"$\hat\phi$", fontsize=9.5)
    ax_b2.set_title(r"Joint $(\hat\phi,\hat\theta)$ density", fontsize=9.5, pad=3.5)

    # =========================================================================
    # PANEL (c): Recalibrated SCRM test information (Figure 12 grammar, 4 cols)
    # =========================================================================
    gs_c = GridSpecFromSubplotSpec(
        2, 4, subplot_spec=outer[2], height_ratios=[1.0, 0.085], wspace=0.32, hspace=0.40
    )
    axes_c = [fig.add_subplot(gs_c[0, col]) for col in range(4)]
    cax_kappa = fig.add_subplot(gs_c[1, 2])
    cax_det = fig.add_subplot(gs_c[1, 3])

    kappa_levels = np.array([0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0])
    det_levels = np.array([0.0, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0])
    kappa_cmap = plt.get_cmap("magma")
    det_cmap = plt.get_cmap("cividis")
    kappa_norm = BoundaryNorm(kappa_levels, ncolors=kappa_cmap.N, clip=True)
    det_norm = BoundaryNorm(det_levels, ncolors=det_cmap.N, clip=True)

    theta_zero = info_u1_889[np.isclose(info_u1_889["theta"], 0.0)].sort_values("phi")
    phi_zero = info_u1_889[np.isclose(info_u1_889["phi"], 0.0)].sort_values("theta")

    # Col 0: Joint information
    axes_c[0].plot(
        theta_zero["phi"],
        theta_zero["I_phi_joint"],
        color="black",
        lw=1.8,
        label=r"$I_{\phi,\mathrm{joint}}(\phi,0)$",
    )
    axes_c[0].plot(
        phi_zero["theta"],
        phi_zero["I_theta_joint"],
        color="0.42",
        ls="--",
        lw=1.8,
        label=r"$I_{\theta,\mathrm{joint}}(0,\theta)$",
    )
    axes_c[0].set_yscale("log")
    axes_c[0].set_xlim(-4.0, 4.0)
    axes_c[0].set_ylim(fig12_info_lim)
    axes_c[0].set_xticks([-4, -2, 0, 2, 4])
    axes_c[0].set_xlabel("Latent-variable level", fontsize=8.5)
    axes_c[0].set_ylabel("Information", fontsize=8.5)
    axes_c[0].set_title("Joint information", fontsize=9.5, pad=3.5)
    axes_c[0].legend(loc="upper right", fontsize=6.9)
    style_axes(axes_c[0])

    axes_c[0].text(
        -0.19,
        1.14,
        "(c)",
        transform=axes_c[0].transAxes,
        fontsize=10.5,
        fontweight="bold",
        va="bottom",
        ha="left",
    )

    # Col 1: Approximate SE
    axes_c[1].plot(
        theta_zero["phi"],
        theta_zero["SE_phi"],
        color="black",
        lw=1.8,
        label=r"$\mathrm{SE}(\hat\phi\mid\theta=0)$",
    )
    axes_c[1].plot(
        phi_zero["theta"],
        phi_zero["SE_theta"],
        color="0.42",
        ls="--",
        lw=1.8,
        label=r"$\mathrm{SE}(\hat\theta\mid\phi=0)$",
    )
    axes_c[1].set_yscale("log")
    axes_c[1].set_xlim(-4.0, 4.0)
    axes_c[1].set_ylim(fig12_se_lim)
    axes_c[1].set_xticks([-4, -2, 0, 2, 4])
    axes_c[1].set_xlabel("Latent-variable level", fontsize=8.5)
    axes_c[1].set_ylabel("Standard error", fontsize=8.5)
    axes_c[1].set_title("Approximate standard error", fontsize=9.5, pad=3.5)
    axes_c[1].legend(loc="lower right", fontsize=6.9)
    style_axes(axes_c[1])

    # Col 2 & 3: Heatmaps
    phi_vals = np.sort(info_u1_889["phi"].unique())
    theta_vals = np.sort(info_u1_889["theta"].unique())
    kappa_mat = info_u1_889.pivot(index="phi", columns="theta", values="kappa_I").loc[phi_vals, theta_vals].to_numpy()
    det_mat = info_u1_889.pivot(index="phi", columns="theta", values="det_I").loc[phi_vals, theta_vals].to_numpy()

    kc = axes_c[2].contourf(theta_vals, phi_vals, kappa_mat, levels=kappa_levels, cmap=kappa_cmap, norm=kappa_norm)
    axes_c[2].contour(theta_vals, phi_vals, kappa_mat, levels=kappa_levels[1:-1], colors="black", linewidths=0.25, alpha=0.30)
    axes_c[2].set_title(r"$\kappa_I(\phi,\theta)$", fontsize=9.5, pad=3.5)

    dc = axes_c[3].contourf(theta_vals, phi_vals, det_mat, levels=det_levels, cmap=det_cmap, norm=det_norm, extend="max")
    axes_c[3].contour(theta_vals, phi_vals, det_mat, levels=det_levels[1:-1], colors="black", linewidths=0.25, alpha=0.30)
    axes_c[3].set_title(r"$\det\mathbf{I}(\phi,\theta)$", fontsize=9.5, pad=3.5)

    for hax in (axes_c[2], axes_c[3]):
        hax.set_xlabel(r"$\theta$", fontsize=9.0)
        hax.set_ylabel(r"$\phi$", fontsize=9.0)
        hax.set_aspect("equal")
        hax.set_xticks([-4, -2, 0, 2, 4])
        hax.set_yticks([-4, -2, 0, 2, 4])
        style_axes(hax)

    kcb = fig.colorbar(kc, cax=cax_kappa, orientation="horizontal", ticks=kappa_levels)
    kcb.ax.tick_params(labelsize=6.8, length=2)
    kcb.set_label(r"$\kappa_I$", fontsize=8.2, labelpad=1.5)

    dcb = fig.colorbar(dc, cax=cax_det, orientation="horizontal", ticks=[0, 1, 10, 50, 250, 1000])
    dcb.ax.tick_params(labelsize=6.8, length=2)
    dcb.set_label(r"$\det\mathbf{I}$", fontsize=8.2, labelpad=1.5)

    out_pdf = PREV_DIR / f"empirical_unit1_sensitivity_abc{suffix}.pdf"
    out_png = PREV_DIR / f"empirical_unit1_sensitivity_abc{suffix}.png"
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(out_png, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_png


def main() -> None:
    t_start = time.perf_counter()
    D1 = load_unit("Unit1")
    D2 = load_unit("Unit2")
    mask889 = D1["s1_count"] < 14
    resp_full = D1["resp"]
    resp_889 = resp_full[mask889]
    P889, N1 = resp_889.shape

    # Load saved full-sample SCRM fits (exact match to Figures 8 & 12)
    with (FIT_ROOT / "Unit1" / "SCRM_free" / "fit.pkl").open("rb") as fh:
        fit_u1_full = pickle.load(fh)
    with (FIT_ROOT / "Unit2" / "SCRM_free" / "fit.pkl").open("rb") as fh:
        fit_u2_full = pickle.load(fh)

    print("=== STEP 1: FIT 5 MODELS ON UNIT 1 SENSITIVITY (N=889) + 1D-NRM PARITY CHECK ===", flush=True)
    table7_rows = []

    # Parity check: 1D-NRM on Unit 1 Full (N=917)
    t0 = time.perf_counter()
    p_1d_full = fit_1d_nrm_ingrid(resp_full, D1["m_d"], D1["n_d"], D1["states"], K_FINE)
    (th0, th1), w0 = grid_2d(0.0, K_FINE)
    pr_1d_full = probs_from_full_beta(p_1d_full["specs"], p_1d_full["params"], th0, th1)
    af_1d_full = abs_fit(resp_full, pr_1d_full, w0, D1["s_lists"], D1["r_lists"], D1["items"], D1["states"])
    mf_1d_full = p_1d_full["modelfit"]
    print(
        f"  [Parity] 1D-NRM Unit 1 Full (N=917): q={mf_1d_full['param_count']}, -2LL={mf_1d_full['-2LL']:.2f}, "
        f"AIC={mf_1d_full['AIC']:.2f}, BIC={mf_1d_full['BIC']:.2f}, MAE={af_1d_full['cat_mae_x1e3']:.2f}, "
        f"SRMSR={af_1d_full['SRMSR_joint']:.4f}, conv={mf_1d_full['converged']} [{time.perf_counter()-t0:.1f}s]",
        flush=True,
    )

    # 1) SCRM (free rho) on N=889
    t0 = time.perf_counter()
    p_scrm889 = fit_scrm_r_ar(
        P889, N1, D1["m_d"], D1["n_d"], D1["states"], resp_889,
        K_coarse=K_COARSE, K_fine=K_FINE, coarse_to_fine=True, est_cov=True, verbose=False,
    )
    (th0s, th1s), ws = grid_2d(p_scrm889["cov_est"], K_FINE)
    prs = probs_from_full_beta(p_scrm889["specs"], p_scrm889["params"], th0s, th1s)
    afs = abs_fit(resp_889, prs, ws, D1["s_lists"], D1["r_lists"], D1["items"], D1["states"])
    mfs = p_scrm889["modelfit"]
    table7_rows.append(
        {
            "Model": "SCRM",
            "rho": round(float(p_scrm889["cov_est"]), 4),
            "q": mfs["param_count"],
            "neg2LL": round(mfs["-2LL"], 2),
            "AIC": round(mfs["AIC"], 2),
            "BIC": round(mfs["BIC"], 2),
            "CAIC": round(mfs["CAIC"], 2),
            "converged": mfs["converged"],
            "stop": mfs["stop_reason"],
            "sec": round(time.perf_counter() - t0, 1),
            **afs,
        }
    )

    # Also check SCRM (rho=0) on N=889 for LRT(rho=0 vs free)
    p_scrm889_r0 = fit_scrm_r_ar(
        P889, N1, D1["m_d"], D1["n_d"], D1["states"], resp_889,
        K_coarse=K_COARSE, K_fine=K_FINE, coarse_to_fine=True, est_cov=False, verbose=False,
    )
    lrt_rho_scrm = float(p_scrm889_r0["modelfit"]["-2LL"] - mfs["-2LL"])
    p_rho_scrm = float(chi2.sf(max(lrt_rho_scrm, 0.0), 1))

    # 2) SCRM-h (free rho) on N=889
    t0 = time.perf_counter()
    p_h889 = fit_scrm_h(
        P889, N1, D1["m_d"], D1["n_d"], D1["states"], resp_889,
        K_coarse=K_COARSE, K_fine=K_FINE, coarse_to_fine=True, est_cov=True, verbose=False,
    )
    (th0h, th1h), wh = grid_2d(p_h889["cov_est"], K_FINE)
    prh = probs_from_full_beta(p_h889["specs"], p_h889["params"], th0h, th1h)
    afh = abs_fit(resp_889, prh, wh, D1["s_lists"], D1["r_lists"], D1["items"], D1["states"])
    mfh = p_h889["modelfit"]
    table7_rows.append(
        {
            "Model": "SCRM-h",
            "rho": round(float(p_h889["cov_est"]), 4),
            "q": mfh["param_count"],
            "neg2LL": round(mfh["-2LL"], 2),
            "AIC": round(mfh["AIC"], 2),
            "BIC": round(mfh["BIC"], 2),
            "CAIC": round(mfh["CAIC"], 2),
            "converged": mfh["converged"],
            "stop": mfh["stop_reason"],
            "sec": round(time.perf_counter() - t0, 1),
            **afh,
        }
    )

    # 3) SCRM-Linear (free rho) on N=889
    t0 = time.perf_counter()
    p_l889 = fit_scrm_linear(
        P889, N1, D1["m_d"], D1["n_d"], D1["states"], resp_889,
        K_coarse=K_COARSE, K_fine=K_FINE, coarse_to_fine=True, est_cov=True, verbose=False,
    )
    (th0l, th1l), wl = grid_2d(p_l889["cov_est"], K_FINE)
    prl = probs_from_full_beta(p_l889["specs"], p_l889["params"], th0l, th1l)
    afl = abs_fit(resp_889, prl, wl, D1["s_lists"], D1["r_lists"], D1["items"], D1["states"])
    mfl = p_l889["modelfit"]
    table7_rows.append(
        {
            "Model": "SCRM-Linear",
            "rho": round(float(p_l889["cov_est"]), 4),
            "q": mfl["param_count"],
            "neg2LL": round(mfl["-2LL"], 2),
            "AIC": round(mfl["AIC"], 2),
            "BIC": round(mfl["BIC"], 2),
            "CAIC": round(mfl["CAIC"], 2),
            "converged": mfl["converged"],
            "stop": mfl["stop_reason"],
            "sec": round(time.perf_counter() - t0, 1),
            **afl,
        }
    )

    # 4) 1D-NRM (ref.) on N=889
    t0 = time.perf_counter()
    p_1d889 = fit_1d_nrm_ingrid(resp_889, D1["m_d"], D1["n_d"], D1["states"], K_FINE)
    pr1 = probs_from_full_beta(p_1d889["specs"], p_1d889["params"], th0, th1)
    af1 = abs_fit(resp_889, pr1, w0, D1["s_lists"], D1["r_lists"], D1["items"], D1["states"])
    mf1 = p_1d889["modelfit"]
    table7_rows.append(
        {
            "Model": "1D-NRM (ref.)",
            "rho": np.nan,
            "q": mf1["param_count"],
            "neg2LL": round(mf1["-2LL"], 2),
            "AIC": round(mf1["AIC"], 2),
            "BIC": round(mf1["BIC"], 2),
            "CAIC": round(mf1["CAIC"], 2),
            "converged": mf1["converged"],
            "stop": mf1["stop_reason"],
            "sec": round(time.perf_counter() - t0, 1),
            **af1,
        }
    )

    # 5) 2D-NRM (ref.) on N=889
    t0 = time.perf_counter()
    p_2d889 = fit_nrm2d_unrestricted(
        P889, N1, D1["m_d"], D1["n_d"], D1["states"], resp_889,
        K_fine=K_FINE, verbose=False,
    )
    pr2 = probs_from_nrm2d(p_2d889["specs"], p_2d889["params"], th0, th1)
    af2 = abs_fit(resp_889, pr2, w0, D1["s_lists"], D1["r_lists"], D1["items"], D1["states"])
    mf2 = p_2d889["modelfit"]
    table7_rows.append(
        {
            "Model": "2D-NRM (ref.)",
            "rho": np.nan,
            "q": mf2["param_count"],
            "neg2LL": round(mf2["-2LL"], 2),
            "AIC": round(mf2["AIC"], 2),
            "BIC": round(mf2["BIC"], 2),
            "CAIC": round(mf2["CAIC"], 2),
            "converged": mf2["converged"],
            "stop": mf2["stop_reason"],
            "sec": round(time.perf_counter() - t0, 1),
            **af2,
        }
    )

    df_t7 = pd.DataFrame(table7_rows)
    df_t7.to_csv(OUT_DIR / "table7_unit1_sensitivity_fit.csv", index=False)
    print("\n--- TABLE 7: Unit 1 Sensitivity (N=889) ---")
    print(
        df_t7[
            ["Model", "rho", "q", "neg2LL", "AIC", "BIC", "CAIC", "cat_mae_x1e3", "SRMSR_joint", "cat_max_abs_z", "cat_pct_z_gt2", "converged"]
        ].to_string(index=False)
    )
    print(f"  LRT SCRM (rho=0 vs free) on N=889: d(-2LL)={lrt_rho_scrm:.2f}, p={p_rho_scrm:.3e}")
    lrt_lin = float(mfl["-2LL"] - mfs["-2LL"])
    df_lin = int(mfs["param_count"] - mfl["param_count"])
    print(f"  LRT SCRM-Linear vs SCRM on N=889:  d(-2LL)={lrt_lin:.2f}, df={df_lin}, p={chi2.sf(lrt_lin, df_lin):.3e}")

    # =========================================================================
    # STEP 2: Item parameter summary (Panel a)
    # =========================================================================
    print("\n=== STEP 2: ITEM PARAMETER MEANS (Unit 1 Full vs Unit 1 N=889 vs Unit 2 Full) ===")
    for ch in ("lambda", "zeta", "tau"):
        _, m_u1f = channel_mean_sequence(fit_u1_full["specs"], fit_u1_full["params"], ch)
        _, m_889 = channel_mean_sequence(p_scrm889["specs"], p_scrm889["params"], ch)
        _, m_u2f = channel_mean_sequence(fit_u2_full["specs"], fit_u2_full["params"], ch)
        print(f"  {ch:6s} | U1 Full: {np.round(m_u1f, 2)}")
        print(f"         | U1 N889: {np.round(m_889, 2)}")
        print(f"         | U2 Full: {np.round(m_u2f, 2)}")

    # =========================================================================
    # STEP 3: Fixed-item back-scoring (Panel b) - both rho=0.297 and rho=0
    # =========================================================================
    print("\n=== STEP 3: BACK-SCORING DIAGNOSTICS (N=917 under N=889 items) ===")
    phi_889, th_889, phi_sd_889, th_sd_889, ll_889 = score_fixed_items(
        p_scrm889["specs"], p_scrm889["params"], p_scrm889["cov_est"], resp_full, K_FINE
    )
    phi_889_r0, th_889_r0, phi_sd_889_r0, th_sd_889_r0, ll_889_r0 = score_fixed_items(
        p_scrm889["specs"], p_scrm889["params"], 0.0, resp_full, K_FINE
    )
    bs_prev = pd.read_csv(OUT_DIR / "backscore_all917.csv")
    bs_prev["phi_cal889"] = phi_889
    bs_prev["theta_cal889"] = th_889
    bs_prev["phi_cal889_rho0"] = phi_889_r0
    bs_prev["theta_cal889_rho0"] = th_889_r0
    bs_prev.to_csv(OUT_DIR / "backscore_all917_extended.csv", index=False)

    m_out = (bs_prev["s1_cnt_u1"] == 14).to_numpy()
    m_main = ~m_out
    ms_u1 = bs_prev["mean_s_u1"].to_numpy(float)
    mr_u1 = bs_prev["mean_r_u1"].to_numpy(float)

    for tag, p_arr, t_arr in [
        ("Cal889 (rho=0.297)", phi_889, th_889),
        ("Cal889 (rho=0.000)", phi_889_r0, th_889_r0),
    ]:
        print(f"\n  [{tag}]")
        for sub_name, mask in [("All 917", np.ones(917, dtype=bool)), ("Main 889", m_main)]:
            r_ps = partial_corr(p_arr[mask], ms_u1[mask], mr_u1[mask])
            r_pr = partial_corr(p_arr[mask], mr_u1[mask], ms_u1[mask])
            r_ts = partial_corr(t_arr[mask], ms_u1[mask], mr_u1[mask])
            r_tr = partial_corr(t_arr[mask], mr_u1[mask], ms_u1[mask])
            print(
                f"    {sub_name:8s}: phi -> r(s|r)={r_ps:+.3f} (R2={r_ps**2:.2f}), r(r|s)={r_pr:+.3f} (R2={r_pr**2:.2f}) | "
                f"theta -> r(s|r)={r_ts:+.3f} (R2={r_ts**2:.2f}), r(r|s)={r_tr:+.3f} (R2={r_tr**2:.2f})"
            )
        print(
            f"    Main 889 corr with Full917: r(phi)={np.corrcoef(p_arr[m_main], bs_prev.loc[m_main,'phi_full'])[0,1]:.4f}, "
            f"r(theta)={np.corrcoef(t_arr[m_main], bs_prev.loc[m_main,'theta_full'])[0,1]:.4f}, "
            f"r(theta, U2)={np.corrcoef(t_arr[m_main], bs_prev.loc[m_main,'scrm_theta_u2'])[0,1]:.4f}"
        )
        print(
            f"    Out28 range: phi=[{p_arr[m_out].min():+.3f}, {p_arr[m_out].max():+.3f}], "
            f"theta=[{t_arr[m_out].min():+.3f}, {t_arr[m_out].max():+.3f}], "
            f"r(theta, U1 mean_r)={np.corrcoef(t_arr[m_out], mr_u1[m_out])[0,1]:+.3f}"
        )

    # Check MRM main-sample stability from saved MRM backscore file
    mrm_bs = pd.read_csv(OUT_DIR / "mrm_unit1_cal889_backscore.csv")
    print(f"\n  MRM backscore columns: {list(mrm_bs.columns)}")
    if "theta_full" in mrm_bs.columns and "theta_cal889" in mrm_bs.columns:
        r_mrm_stab = float(np.corrcoef(mrm_bs.loc[m_main, "theta_full"], mrm_bs.loc[m_main, "theta_cal889"])[0, 1])
        print(f"  MRM main-889 stability r(full, cal889) = {r_mrm_stab:.4f}")

    # =========================================================================
    # STEP 4: Fisher Information Surface (Panel c)
    # =========================================================================
    print("\n=== STEP 4: FISHER INFORMATION SURFACE (SCRM & SCRM-h, N=889 vs Full Units) ===")
    surf_u1_full, sum_u1_full = compute_information_surface(
        fit_u1_full["specs"], fit_u1_full["params"], "SCRM", "Unit1_Full_917", float(fit_u1_full["cov_est"])
    )
    surf_u1_889, sum_u1_889 = compute_information_surface(
        p_scrm889["specs"], p_scrm889["params"], "SCRM", "Unit1_Sens_889", float(p_scrm889["cov_est"])
    )
    surf_u2_full, sum_u2_full = compute_information_surface(
        fit_u2_full["specs"], fit_u2_full["params"], "SCRM", "Unit2_Full_917", float(fit_u2_full["cov_est"])
    )
    _, sum_u1h_889 = compute_information_surface(
        p_h889["specs"], p_h889["params"], "SCRM-h", "Unit1_Sens_889", float(p_h889["cov_est"])
    )

    surf_u1_889.to_csv(OUT_DIR / "unit1_cal889_information_surface.csv", index=False)
    df_info_sum = pd.DataFrame([sum_u1_full, sum_u1_889, sum_u2_full, sum_u1h_889])
    df_info_sum.to_csv(OUT_DIR / "unit1_cal889_information_summary.csv", index=False)

    cols_show = [
        "label", "model", "origin_I_phi_joint", "origin_I_theta_joint",
        "origin_SE_phi", "origin_SE_theta", "origin_kappa_I",
        "central_mean_kappa_I", "central_mean_det_I",
        "slice_peak_I_phi_joint", "slice_peak_phi_at",
        "slice_peak_I_theta_joint", "slice_peak_theta_at",
    ]
    print(df_info_sum[cols_show].round(3).to_string(index=False))

    # Compute exact Figure 12 y-limits from saved workbook_data/information_surface.csv
    wb_surf = pd.read_csv(WORKBOOK_DATA / "information_surface.csv")
    wb_scrm = wb_surf[wb_surf["model"].eq("SCRM")].copy()
    info_vals, se_vals = [], []
    for unit in ("Unit1", "Unit2"):
        d_u = wb_scrm[wb_scrm["unit"].eq(unit)]
        tz = d_u[np.isclose(d_u["theta"], 0.0) & d_u["phi"].between(-4.0, 4.0)]
        pz = d_u[np.isclose(d_u["phi"], 0.0) & d_u["theta"].between(-4.0, 4.0)]
        info_vals.extend([tz["I_phi_joint"].to_numpy(), pz["I_theta_joint"].to_numpy()])
        se_vals.extend([tz["SE_phi"].to_numpy(), pz["SE_theta"].to_numpy()])
    info_all = np.concatenate(info_vals)
    se_all = np.concatenate(se_vals)
    fig12_info_lim = (float(info_all.min()) * 0.85, float(info_all.max()) * 1.15)
    fig12_se_lim = (float(se_all.min()) * 0.85, float(se_all.max()) * 1.15)
    print(f"\n  Exact Figure 12 y-limits: info={fig12_info_lim}, SE={fig12_se_lim}")

    # Check whether Unit 1 N=889 slices stay inside Figure 12 y-limits
    tz889 = surf_u1_889[np.isclose(surf_u1_889["theta"], 0.0)]
    pz889 = surf_u1_889[np.isclose(surf_u1_889["phi"], 0.0)]
    u889_info_min = min(float(tz889["I_phi_joint"].min()), float(pz889["I_theta_joint"].min()))
    u889_info_max = max(float(tz889["I_phi_joint"].max()), float(pz889["I_theta_joint"].max()))
    u889_se_min = min(float(tz889["SE_phi"].min()), float(pz889["SE_theta"].min()))
    u889_se_max = max(float(tz889["SE_phi"].max()), float(pz889["SE_theta"].max()))
    print(f"  Unit 1 N=889 slice range: info=({u889_info_min:.4f}, {u889_info_max:.4f}), SE=({u889_se_min:.4f}, {u889_se_max:.4f})")

    # Save calibrated N=889 fit pickle for reproducibility
    with (OUT_DIR / "unit1_scrm_cal889_fit.pkl").open("wb") as fh:
        pickle.dump(p_scrm889, fh)

    # =========================================================================
    # STEP 5: Generate Figure 13 previews (both rho=0.297 and rho=0 for panel b)
    # =========================================================================
    print("\n=== STEP 5: GENERATE FIGURE 13 PREVIEWS ===")
    p1 = make_figure13(
        fit_u1_full, p_scrm889, fit_u2_full, bs_prev, D1["mean_keys"],
        surf_u1_889, fig12_info_lim, fig12_se_lim, use_rho0_for_b=False, suffix="_rho_free",
    )
    p2 = make_figure13(
        fit_u1_full, p_scrm889, fit_u2_full, bs_prev, D1["mean_keys"],
        surf_u1_889, fig12_info_lim, fig12_se_lim, use_rho0_for_b=True, suffix="_rho0",
    )
    print(f"  Saved previews:\n    {p1}\n    {p2}")
    print(f"\nDone in {time.perf_counter() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
