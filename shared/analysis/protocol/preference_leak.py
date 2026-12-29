"""r–s confound consequences: does 1D ϑ absorb s̄ that SCRM-r assigns to γ?

Design confound: item (n,m) and scoring rules entangle liberality s with correctness r=2h-s.
When r(s̄,r̄) is high, a single latent cannot separate both — SCRM-r's A_s·γ + R_r·θ split
is the measurement-meaningful response. Metrics here quantify how much 1D ϑ still carries
s̄ after controlling θ (preference / liberality leak into ability).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from analysis.protocol.metrics import corr, partial_corr
from sim.score_trad import person_mean_s_r


def _orient(est: np.ndarray, target: np.ndarray) -> np.ndarray:
    e = np.asarray(est, dtype=np.float64).copy()
    if corr(e, target) < 0:
        e = -e
    return e


def _latent_row(
    *,
    tag: str,
    model: str,
    v: np.ndarray,
    sbar: np.ndarray,
    rbar: np.ndarray,
    g_ref: np.ndarray,
    t_ref: np.ndarray,
) -> dict:
    return {
        "tag": tag,
        "model": model,
        "r_v_sbar": corr(v, sbar),
        "r_v_rbar": corr(v, rbar),
        "r_v_sbar_given_theta": partial_corr(v, sbar, t_ref),
        "r_v_rbar_given_gamma": partial_corr(v, rbar, g_ref),
        "r_v_gamma": corr(v, g_ref),
        "r_v_theta": corr(v, t_ref),
        "r_v_gamma_given_theta": partial_corr(v, g_ref, t_ref),
        "r_v_theta_given_gamma": partial_corr(v, t_ref, g_ref),
    }


def preference_leak_table(
    fits: Dict[str, Dict],
    response_index: np.ndarray,
    state_design,
    *,
    tag: str = "",
    scrm_r_label: str = "SCRM-r",
) -> pd.DataFrame:
    """
    Compare SCRM-r (γ, θ) vs 1D models on liberality (s̄) and correctness (r̄) alignment.

    Key diagnostic for GPCM_PM / GPCM_TF:
      r(ϑ, s̄ | θ_SCRM-r)  — preference still in ϑ after controlling multidim θ
    versus SCRM-r:
      r(γ, s̄ | θ)         — dedicated liberality channel
      r(θ, s̄ | γ)         — should stay low (θ not polluted by s̄)
    """
    if scrm_r_label not in fits:
        return pd.DataFrame()

    g = np.asarray(fits[scrm_r_label]["gamma"], dtype=np.float64).ravel()
    t = np.asarray(fits[scrm_r_label]["theta"], dtype=np.float64).ravel()
    sbar, rbar = person_mean_s_r(response_index, state_design)

    rows = [
        _latent_row(tag=tag, model=f"{scrm_r_label}_γ", v=g, sbar=sbar, rbar=rbar, g_ref=g, t_ref=t),
        _latent_row(tag=tag, model=f"{scrm_r_label}_θ", v=t, sbar=sbar, rbar=rbar, g_ref=g, t_ref=t),
    ]

    for label, fit in fits.items():
        if label in (scrm_r_label, "SCRM-h") or "eap" not in fit:
            continue
        v = _orient(fit["eap"], t)
        rows.append(
            _latent_row(
                tag=tag, model=label, v=v, sbar=sbar, rbar=rbar, g_ref=g, t_ref=t
            )
        )

    df = pd.DataFrame(rows)
    g_row = df[df.model == f"{scrm_r_label}_γ"].iloc[0]
    t_row = df[df.model == f"{scrm_r_label}_θ"].iloc[0]
    df["delta_sbar_given_theta_vs_gamma"] = df["r_v_sbar_given_theta"] - float(
        g_row["r_v_sbar_given_theta"]
    )
    df["delta_rbar_given_gamma_vs_theta"] = df["r_v_rbar_given_gamma"] - float(
        t_row["r_v_rbar_given_gamma"]
    )
    return df


def preference_leak_summary(df: pd.DataFrame, scrm_r_label: str = "SCRM-r") -> pd.DataFrame:
    """One row per 1D model: leak indices relative to SCRM-r γ/θ."""
    if df.empty:
        return pd.DataFrame()
    g = df[df.model == f"{scrm_r_label}_γ"].iloc[0]
    t = df[df.model == f"{scrm_r_label}_θ"].iloc[0]
    one_d = df[~df.model.str.startswith(scrm_r_label)].copy()
    rows = []
    for _, r in one_d.iterrows():
        rows.append(
            {
                "unit": r.get("tag", r.get("unit", "")),
                "model": r["model"],
                "r_v_sbar_given_theta": r["r_v_sbar_given_theta"],
                "r_v_gamma_given_theta": r["r_v_gamma_given_theta"],
                "pref_in_ability": r["r_v_sbar_given_theta"],
                "gamma_leak": r["r_v_gamma_given_theta"],
                "vs_SCRM-r_gamma_sbar": r["r_v_sbar_given_theta"] - g["r_v_sbar_given_theta"],
                "vs_SCRM-r_theta_sbar": r["r_v_sbar_given_theta"] - t["r_v_sbar_given_theta"],
                "theta_dominance": r["r_v_theta_given_gamma"],
            }
        )
    return pd.DataFrame(rows)
