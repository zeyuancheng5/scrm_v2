"""Conditional SE / information summaries (SCRM-r & SCRM-h Fisher SE + optional person PSD)."""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np
import pandas as pd

from analysis.fisher.metrics import FISHER_CORE_COLUMNS, fisher_summary_to_core


def _fisher_se_summary(
  fit: Dict,
  *,
  fisher_mod,
  border: tuple[float, float] = (-4.0, 4.0),
  K: int = 61,
  abs_theta_max: float = 2.0,
) -> Dict[str, float]:
  """
  Fisher information SE along γ≈0, summarized on |θ|≤abs_theta_max.

  Primary scalar: mean SE(θ|γ) on that slice (comparable across SCRM-r/SCRM-h).
  """
  g_flat, t_flat, _, t_1d = fisher_mod.make_latent_grid(border=border, K=K)
  info = fisher_mod.test_fisher(fit["specs"], fit["params"], g_flat, t_flat)
  sl = fisher_mod.slice_gamma0(info, g_flat, t_flat, t_1d)
  th = sl["theta"]
  mid = np.abs(th) <= abs_theta_max
  se_tg = sl["se_theta_given_gamma"][mid]
  se_gt = sl["se_gamma_given_theta"][mid]
  se_t = sl["se_theta"][mid]
  se_g = sl["se_gamma"][mid]
  i_tg = sl["I_theta_given_gamma"][mid]
  i_gt = sl["I_gamma_given_theta"][mid]
  i_cross = sl["I_gt"][mid]
  det = sl["det"][mid]
  i_gg = sl["I_gg"][mid]
  i_tt = sl["I_tt"][mid]
  denom = np.sqrt(np.maximum(i_gg * i_tt, 1e-24))
  i0 = int(np.argmin(np.abs(th)))
  out = {
    "mean_se_theta_given_gamma_abs_le_2": float(np.mean(se_tg)),
    "median_se_theta_given_gamma_abs_le_2": float(np.median(se_tg)),
    "mean_se_gamma_given_theta_abs_le_2": float(np.mean(se_gt)),
    "mean_se_theta_joint_abs_le_2": float(np.mean(se_t)),
    "mean_se_gamma_joint_abs_le_2": float(np.mean(se_g)),
    "mean_I_theta_given_gamma_abs_le_2": float(np.mean(i_tg)),
    "mean_I_gamma_given_theta_abs_le_2": float(np.mean(i_gt)),
    "mean_I_gg_abs_le_2": float(np.mean(i_gg)),
    "mean_I_tt_abs_le_2": float(np.mean(i_tt)),
    "mean_I_gt_abs_le_2": float(np.mean(i_cross)),
    "mean_abs_I_gt_abs_le_2": float(np.mean(np.abs(i_cross))),
    "kappa_I_abs_le_2": float(np.mean(np.abs(i_cross) / denom)),
    "mean_abs_corr_I_gt_abs_le_2": float(np.mean(np.abs(i_cross) / denom)),
    "mean_det_abs_le_2": float(np.mean(det)),
    "mean_log_det_abs_le_2": float(np.mean(np.log(np.maximum(det, 1e-24)))),
    "se_theta_given_gamma_at_0": float(sl["se_theta_given_gamma"][i0]),
    "se_gamma_given_theta_at_0": float(sl["se_gamma_given_theta"][i0]),
    "theta_grid": th,
    "se_theta_given_gamma": sl["se_theta_given_gamma"],
  }
  out.update(fisher_summary_to_core(out))
  return out


def scrm_r_info_se_summary(
  fit: Dict,
  *,
  border: tuple[float, float] = (-4.0, 4.0),
  K: int = 61,
  abs_theta_max: float = 2.0,
) -> Dict[str, float]:
  from estimators.scrm_r import fisher as fisher_mod

  return _fisher_se_summary(
    fit, fisher_mod=fisher_mod, border=border, K=K, abs_theta_max=abs_theta_max
  )


def l2_info_se_summary(
  fit: Dict,
  *,
  border: tuple[float, float] = (-4.0, 4.0),
  K: int = 61,
  abs_theta_max: float = 2.0,
) -> Dict[str, float]:
  from estimators.scrm_h import fisher as fisher_mod

  return _fisher_se_summary(
    fit, fisher_mod=fisher_mod, border=border, K=K, abs_theta_max=abs_theta_max
  )


def _person_psd(
  fit: Dict,
  response_index: np.ndarray,
  *,
  build_bundles: Callable,
  e_step_cached: Callable,
  ghnodes_2d: Callable,
  K: int = 21,
) -> Dict[str, float]:
  from estimators.scrm_r.fisher import eap_posterior_sd

  (th0, th1), weight = ghnodes_2d(cov=0.0, K=K)
  bundles = build_bundles(fit["specs"], th0, th1)
  w, _ = e_step_cached(fit["specs"], fit["params"], response_index, bundles, weight)
  _, _, psd_g, psd_t = eap_posterior_sd(w, th0, th1)
  return {
    "mean_psd_gamma": float(np.mean(psd_g)),
    "mean_psd_theta": float(np.mean(psd_t)),
    "median_psd_gamma": float(np.median(psd_g)),
    "median_psd_theta": float(np.median(psd_t)),
  }


def scrm_r_person_psd(fit: Dict, response_index: np.ndarray, K: int = 21) -> Dict[str, float]:
  from estimators.scrm_r.fit import _build_cached_bundles, e_step_cached
  from estimators.scrm_r.quadrature import ghnodes_2d

  return _person_psd(
    fit,
    response_index,
    build_bundles=_build_cached_bundles,
    e_step_cached=e_step_cached,
    ghnodes_2d=ghnodes_2d,
    K=K,
  )


def l2_person_psd(fit: Dict, response_index: np.ndarray, K: int = 21) -> Dict[str, float]:
  from estimators.scrm_h.estep import build_cached_bundles, e_step_cached
  from estimators.scrm_h.quadrature import ghnodes_2d

  return _person_psd(
    fit,
    response_index,
    build_bundles=build_cached_bundles,
    e_step_cached=e_step_cached,
    ghnodes_2d=ghnodes_2d,
    K=K,
  )


def _append_fisher_row(
  row: Dict,
  fit: Dict,
  *,
  summary_fn,
  psd_fn,
  response_index: np.ndarray | None,
  compute_psd: bool,
  abs_theta_max: float,
) -> None:
  try:
    info = summary_fn(fit, abs_theta_max=abs_theta_max)
    row["mean_se_theta_given_gamma"] = info["mean_se_theta_given_gamma_abs_le_2"]
    row["median_se_theta_given_gamma"] = info["median_se_theta_given_gamma_abs_le_2"]
    row["mean_se_gamma_given_theta"] = info["mean_se_gamma_given_theta_abs_le_2"]
    row["mean_se_theta_joint"] = info["mean_se_theta_joint_abs_le_2"]
    row["mean_se_gamma_joint"] = info["mean_se_gamma_joint_abs_le_2"]
    row["mean_I_theta_given_gamma"] = info["mean_I_theta_given_gamma_abs_le_2"]
    row["mean_I_gamma_given_theta"] = info["mean_I_gamma_given_theta_abs_le_2"]
    row["mean_I_gg"] = info["mean_I_gg_abs_le_2"]
    row["mean_I_tt"] = info["mean_I_tt_abs_le_2"]
    row["mean_I_gt"] = info["mean_I_gt_abs_le_2"]
    row["mean_abs_I_gt"] = info["mean_abs_I_gt_abs_le_2"]
    row["mean_abs_corr_I_gt"] = info["mean_abs_corr_I_gt_abs_le_2"]
    row["kappa_I"] = info["kappa_I"]
    row["mean_det"] = info["mean_det"]
    row["mean_log_det"] = info["mean_log_det"]
    row["se_theta_given_gamma_at_0"] = info["se_theta_given_gamma_at_0"]
    row["se_gamma_given_theta_at_0"] = info["se_gamma_given_theta_at_0"]
    for col in FISHER_CORE_COLUMNS:
      if col in info:
        row[col] = info[col]
  except Exception as exc:  # noqa: BLE001
    row["fisher_se_error"] = str(exc)
  if compute_psd and response_index is not None:
    try:
      row.update(psd_fn(fit, response_index))
    except Exception as exc:  # noqa: BLE001
      row["psd_error"] = str(exc)


def info_se_table(
  fits: Dict[str, Dict],
  response_index: np.ndarray | None = None,
  tag: str = "",
  compute_psd: bool = True,
  abs_theta_max: float = 2.0,
) -> pd.DataFrame:
  rows = []
  for label, fit in fits.items():
    row: Dict = {"tag": tag, "model": label}
    if label.startswith("SCRM-r") and "specs" in fit:
      _append_fisher_row(
        row,
        fit,
        summary_fn=scrm_r_info_se_summary,
        psd_fn=scrm_r_person_psd,
        response_index=response_index,
        compute_psd=compute_psd,
        abs_theta_max=abs_theta_max,
      )
    elif label == "SCRM-h" and "specs" in fit:
      _append_fisher_row(
        row,
        fit,
        summary_fn=l2_info_se_summary,
        psd_fn=l2_person_psd,
        response_index=response_index,
        compute_psd=compute_psd,
        abs_theta_max=abs_theta_max,
      )
    if "gamma" in fit:
      row["sd_eap_gamma"] = float(np.std(fit["gamma"]))
      row["sd_eap_theta"] = float(np.std(fit["theta"]))
      if "theta" in fit:
        g = np.asarray(fit["gamma"], dtype=np.float64).ravel()
        t = np.asarray(fit["theta"], dtype=np.float64).ravel()
        row["r_gamma_theta"] = float(np.corrcoef(g, t)[0, 1])
    if "eap" in fit:
      e = np.asarray(fit["eap"], dtype=np.float64)
      row["sd_eap_1d"] = float(np.std(e))
      row["mean_se_testinfo_abs_le_2"] = float(fit.get("mean_se_abs_le_2", np.nan))
      row["median_se_testinfo_abs_le_2"] = float(fit.get("median_se_abs_le_2", np.nan))
      row["se_testinfo_at_0"] = float(fit.get("se_at_0", np.nan))
      if "eap_se" in fit:
        row["mean_person_eap_se"] = float(np.nanmean(fit["eap_se"]))
    rows.append(row)
  return pd.DataFrame(rows)


def l_series_info_compare(
  fits: Dict[str, Dict],
  response_index: np.ndarray,
  state_design,
  tag: str = "",
  *,
  scrm_r_label: str = "SCRM-r",
  l2_label: str = "SCRM-h",
  abs_theta_max: float = 2.0,
) -> pd.DataFrame:
  """
  Side-by-side L-series Fisher information + role alignment for SCRM-r vs SCRM-h.

  Lower mean_abs_corr_I_gt ⇒ cleaner γ/θ decomposition at the test level.
  Lower mean_se_theta_given_gamma ⇒ higher conditional precision for θ.
  """
  from analysis.protocol.role import role_metrics

  se = info_se_table(
    {k: v for k, v in fits.items() if k in (scrm_r_label, l2_label)},
    response_index=response_index,
    tag=tag,
    compute_psd=True,
    abs_theta_max=abs_theta_max,
  )
  role_rows = []
  for label in (scrm_r_label, l2_label):
    if label not in fits:
      continue
    m = role_metrics(
      fits[label]["gamma"],
      fits[label]["theta"],
      response_index,
      state_design,
    )
    role_rows.append({"tag": tag, "model": label, **m})
  role_df = pd.DataFrame(role_rows)
  if len(se) and len(role_df):
    out = se.merge(role_df, on=["tag", "model"], how="outer")
  else:
    out = se if len(se) else role_df
  return out
