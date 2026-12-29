"""1D latent disentangle: r(ϑ, γ | θ) for NRM and GPCM — liberality leak into ability."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from analysis.protocol.metrics import corr, partial_corr


def _orient(est: np.ndarray, target: np.ndarray) -> np.ndarray:
    e = np.asarray(est, dtype=np.float64).copy()
    if corr(e, target) < 0:
        e = -e
    return e


def disentangle_vs_scrm_r(
    gpcm_eap: np.ndarray,
    gamma: np.ndarray,
    theta: np.ndarray,
    method: str,
) -> Dict[str, float]:
    """Partial corr of GPCM ϑ with γ given θ (θ from SCRM-r)."""
    g = np.asarray(gamma, dtype=np.float64).ravel()
    t = np.asarray(theta, dtype=np.float64).ravel()
    v = _orient(gpcm_eap, t)
    return {
        "gpcm_method": method,
        "r_vartheta_t": corr(v, t),
        "r_vartheta_g": corr(v, g),
        "r_vartheta_g_given_t": partial_corr(v, g, t),
        "r_vartheta_t_given_g": partial_corr(v, t, g),
    }


def _one_d_labels(fits: Dict[str, Dict]) -> list:
    """NRM + GPCM_* fits that expose a 1D EAP score."""
    out = []
    for label in fits:
        if label == "NRM" or label.startswith("GPCM_"):
            if "eap" in fits[label]:
                out.append(label)
    return out


def disentangle_table(
    fits: Dict[str, Dict],
    tag: str = "",
    scrm_r_label: str = "SCRM-r",
    true_gamma: Optional[np.ndarray] = None,
    true_theta: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    if true_gamma is None or true_theta is None:
        if scrm_r_label not in fits:
            return pd.DataFrame()
        ref = fits[scrm_r_label]
        g = ref["gamma"]
        t = ref["theta"]
        ref_latent = scrm_r_label
    else:
        g = true_gamma
        t = true_theta
        ref_latent = "true"
    rows = []
    for label in _one_d_labels(fits):
        fit = fits[label]
        method = fit.get("method", label.split("_", 1)[-1] if label.startswith("GPCM_") else "NRM")
        m = disentangle_vs_scrm_r(fit["eap"], g, t, method=str(method))
        rows.append({"tag": tag, "model": label, "ref_latent": ref_latent, **m})
    return pd.DataFrame(rows)
