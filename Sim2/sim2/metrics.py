"""Recovery metrics for one fitted replication.

Definitions are copied from the previous Sim2 analysis
(``Simulation_2_Channel_Strength/code/02_summarize_sim2_4_2.py``) so numbers stay
comparable with the published 4-2 tables:

  rmse_phi      = RMSE of dimension-1 EAP against the true gamma
  rmse_theta    = RMSE of dimension-2 EAP against the true theta
  phi_s_partial = partial corr(dim1 score, observed mean s | dim2 score)
  theta_r_partial = partial corr(dim2 score, observed mean r | dim1 score)
  phi_r_partial = partial corr(dim1 score, observed mean r | dim2 score)
  theta_s_partial = partial corr(dim2 score, observed mean s | dim1 score)

``mean_s``, ``mean_r``, ``mean_h`` are the person's observed averages over items
(r = 2h - s per item).  They are the only "external" summaries used; no rotation
of the fitted axes is applied anywhere.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

_EPS = 1e-12


# --------------------------------------------------------------------------- basics
def corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size != y.size or x.size < 3:
        return float("nan")
    if float(np.std(x)) < _EPS or float(np.std(y)) < _EPS:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def residualize(y: np.ndarray, control: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64).ravel()
    C = np.asarray(control, dtype=np.float64)
    if C.ndim == 1:
        C = C[:, None]
    X = np.column_stack([np.ones(C.shape[0]), C])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def partial_corr(x: np.ndarray, y: np.ndarray, control) -> float:
    return corr(residualize(x, control), residualize(y, control))


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size != b.size or a.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((a - b) ** 2)))


# --------------------------------------------------------------------------- observed
def person_observed_summaries(
    response_index: np.ndarray,
    state_design: Sequence[Sequence] | np.ndarray,
) -> Dict[str, np.ndarray]:
    """Per-person observed mean s, mean r and mean h (averaged over items)."""
    resp = np.asarray(response_index)
    P, N = resp.shape
    mean_s = np.zeros(P, dtype=np.float64)
    mean_r = np.zeros(P, dtype=np.float64)
    mean_h = np.zeros(P, dtype=np.float64)
    for i in range(N):
        st = np.asarray(state_design[i], dtype=np.float64)
        picked = st[resp[:, i]]
        s = picked[:, 0]
        h = picked[:, 1]
        mean_s += s
        mean_h += h
        mean_r += 2.0 * h - s
    return {"mean_s": mean_s / N, "mean_r": mean_r / N, "mean_h": mean_h / N}


# --------------------------------------------------------------------------- channels
def s_channel_profile(params: np.ndarray, spec) -> np.ndarray | None:
    """The model-implied channel curve over the item's distinct s levels.

    * SCRM / SCRM-h : ``A_s`` level vector (one entry per distinct s level)
    * SCRM-Linear   : ``alpha_s * (s - mean_s)`` at each distinct s level
    * 2D-NRM        : ``None`` — its two axes are free, there is no s channel to read off
    """
    p = np.asarray(params, dtype=np.float64)
    if not hasattr(spec, "s_vals"):
        # 2D-NRM(unrestricted): no s channel parameterization at all
        return None
    s_vals = np.asarray(spec.s_vals, dtype=np.float64)
    levels = np.unique(s_vals)
    if hasattr(spec, "A_slice"):
        # A_slice indexes the level vector directly (length n_a == #distinct s)
        return p[spec.A_slice].astype(np.float64)
    if hasattr(spec, "alpha_s_idx"):
        centred = levels - float(np.mean(s_vals))
        return float(p[spec.alpha_s_idx]) * centred
    return None


def s_channel_recovery(
    params_fit: np.ndarray,
    spec_fit,
    params_true: np.ndarray,
    spec_true,
) -> Dict[str, float]:
    """Compare the fitted s channel curve with the true one, item by item."""
    fit = s_channel_profile(params_fit, spec_fit)
    true = s_channel_profile(params_true, spec_true)
    if fit is None or true is None or fit.size != true.size:
        return {"rmse_A_s": float("nan"), "corr_A_s": float("nan"),
                "rel_rmse_A_s": float("nan"), "span_A_s_true": float("nan")}
    d = float(np.ptp(true))
    r = rmse(fit, true)
    return {
        "rmse_A_s": r,
        "corr_A_s": corr(fit, true),
        "rel_rmse_A_s": r / d if d > _EPS else float("nan"),
        "span_A_s_true": d,
    }


# --------------------------------------------------------------------------- one rep
LATENT_KEYS = (
    "rmse_phi", "rmse_theta",
    "rmse_phi_signaligned", "rmse_theta_signaligned",
    "phi_phi_true", "phi_theta_true", "theta_theta_true", "theta_phi_true",
    "abs_phi_phi_true", "abs_phi_theta_true",
    "abs_theta_theta_true", "abs_theta_phi_true",
    "phi_s_partial", "theta_r_partial", "phi_r_partial", "theta_s_partial",
)


def _sign_align(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Flip the sign of ``x`` if that makes it positively correlated with ``ref``.

    Only a sign is allowed, never a rotation: this keeps the 2D-NRM honest (its
    two axes are free, so a score vector can be recovered perfectly but stored
    with a flipped sign) while making the RMSE column readable.
    """
    r = corr(x, ref)
    if r != r:          # NaN
        return np.asarray(x, dtype=np.float64)
    return np.asarray(x, dtype=np.float64) * (1.0 if r >= 0 else -1.0)


def recovery_metrics(
    *,
    phi_hat: np.ndarray,
    theta_hat: np.ndarray,
    gamma_true: np.ndarray,
    theta_true: np.ndarray,
    obs: Dict[str, np.ndarray],
) -> Dict[str, float]:
    sbar, rbar = obs["mean_s"], obs["mean_r"]
    c11 = corr(phi_hat, gamma_true)
    c12 = corr(phi_hat, theta_true)
    c22 = corr(theta_hat, theta_true)
    c21 = corr(theta_hat, gamma_true)
    return {
        "rmse_phi": rmse(phi_hat, gamma_true),
        "rmse_theta": rmse(theta_hat, theta_true),
        "rmse_phi_signaligned": rmse(_sign_align(phi_hat, gamma_true), gamma_true),
        "rmse_theta_signaligned": rmse(_sign_align(theta_hat, theta_true), theta_true),
        "phi_phi_true": c11,
        "phi_theta_true": c12,
        "theta_theta_true": c22,
        "theta_phi_true": c21,
        # absolute versions are what the earlier summary tables aggregated
        "abs_phi_phi_true": abs(c11),
        "abs_phi_theta_true": abs(c12),
        "abs_theta_theta_true": abs(c22),
        "abs_theta_phi_true": abs(c21),
        "phi_s_partial": partial_corr(phi_hat, sbar, theta_hat),
        "theta_r_partial": partial_corr(theta_hat, rbar, phi_hat),
        "phi_r_partial": partial_corr(phi_hat, rbar, theta_hat),
        "theta_s_partial": partial_corr(theta_hat, sbar, phi_hat),
    }


def ic_from_loglik(loglik: float, q: int, P: int) -> Dict[str, float]:
    """AIC / BIC / CAIC exactly as the earlier tables computed them."""
    n2ll = -2.0 * float(loglik)
    q = int(q)
    logP = float(np.log(int(P)))
    return {
        "neg2LL": n2ll,
        "AIC": n2ll + 2.0 * q,
        "BIC": n2ll + q * logP,
        "CAIC": n2ll + q * (logP + 1.0),
    }


# ------------------------------------------------------------------ one-dim (mirt)
def unidim_metrics(
    *,
    score: np.ndarray,
    gamma_true: np.ndarray,
    theta_true: np.ndarray,
    obs: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Metrics for a single-dimension model (NRM / DI-2PL / TF-GPCM).

    The paper never claims these models separate the two generating variables, so
    the informative numbers are the two *absolute* correlations with the truth
    plus the two correlations with the observed channel summaries:

        uni_r_phi / uni_r_theta      r(ϑ̂, φ) and r(ϑ̂, θ)
        corr_s_obs / corr_r_obs      r(ϑ̂, observed mean s) and r(ϑ̂, observed mean r)

    Partial correlations are undefined here (there is no second latent dimension
    to condition on), so they are written as NaN rather than quietly reusing the
    one-dimensional analogue -- otherwise a table that mixes model families would
    look as if it had held something constant that it never held.
    """
    sc = np.asarray(score, dtype=np.float64).ravel()
    r_phi = corr(sc, gamma_true)
    r_theta = corr(sc, theta_true)
    sbar = obs["mean_s"]
    rbar = obs["mean_r"]
    return {
        # literal recovery, kept for symmetry with the two-dimensional records
        "rmse_phi": rmse(sc, gamma_true),
        "rmse_theta": rmse(sc, theta_true),
        "phi_phi_true": r_phi,
        "theta_theta_true": r_theta,
        "phi_theta_true": float("nan"),
        "theta_phi_true": float("nan"),
        "abs_phi_phi_true": abs(r_phi),
        "abs_theta_theta_true": abs(r_theta),
        "abs_phi_theta_true": float("nan"),
        "abs_theta_phi_true": float("nan"),
        # the two numbers the paper actually reports for these models
        "uni_r_phi": r_phi,
        "uni_r_theta": r_theta,
        "abs_uni_r_phi": abs(r_phi),
        "abs_uni_r_theta": abs(r_theta),
        "corr_s_obs": corr(sc, sbar),
        "corr_r_obs": corr(sc, rbar),
        # undefined for a one-dimensional model
        "phi_s_partial": float("nan"),
        "theta_r_partial": float("nan"),
        "phi_r_partial": float("nan"),
        "theta_s_partial": float("nan"),
    }
