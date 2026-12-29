"""
Split-A: high vs low liberality (γ) groups; expect Δγ large, Δθ ≈ 0.

- Emp / default: median-split on estimated γ (EAP).
- Sim (optional): median-split on true γ when provided.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


def _delta_means(y: np.ndarray, high: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64).ravel()
    high = np.asarray(high, dtype=bool).ravel()
    if high.sum() == 0 or (~high).sum() == 0:
        return float("nan")
    return float(y[high].mean() - y[~high].mean())


def split_a_metrics(
    gamma_hat: np.ndarray,
    theta_hat: np.ndarray,
    *,
    true_gamma: Optional[np.ndarray] = None,
    use_true_gamma: bool = False,
) -> Dict[str, float]:
    g = np.asarray(gamma_hat, dtype=np.float64).ravel()
    t = np.asarray(theta_hat, dtype=np.float64).ravel()
    if use_true_gamma:
        if true_gamma is None:
            raise ValueError("use_true_gamma=True requires true_gamma")
        splitter = np.asarray(true_gamma, dtype=np.float64).ravel()
        mode = "true_gamma"
    else:
        splitter = g
        mode = "eap_gamma"
    med = float(np.median(splitter))
    high = splitter >= med
    return {
        "split_mode": mode,
        "n_high": int(high.sum()),
        "n_low": int((~high).sum()),
        "delta_gamma_hat": _delta_means(g, high),
        "delta_theta_hat": _delta_means(t, high),
        "median_split": med,
    }


def split_a_table(
    fits: Dict[str, Dict],
    tag: str = "",
    true_gamma: Optional[np.ndarray] = None,
    use_true_gamma: bool = False,
) -> pd.DataFrame:
    rows = []
    for label, fit in fits.items():
        if "gamma" not in fit or "theta" not in fit:
            continue
        m = split_a_metrics(
            fit["gamma"],
            fit["theta"],
            true_gamma=true_gamma,
            use_true_gamma=use_true_gamma,
        )
        rows.append({"tag": tag, "model": label, **m})
    return pd.DataFrame(rows)
