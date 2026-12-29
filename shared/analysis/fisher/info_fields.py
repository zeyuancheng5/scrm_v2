"""Fisher information scalars for ChannelPlus s3plus_fit.json."""
from __future__ import annotations

from typing import Dict

from analysis.fisher.metrics import FISHER_CORE_COLUMNS

INFO_SCALAR_KEYS = FISHER_CORE_COLUMNS + (
    "se_gamma_at_0",
    "se_theta_at_0",
)

_INTERNAL_MAP = {
    "I_gamma_joint": "I_gamma_joint",
    "I_theta_joint": "I_theta_joint",
    "mean_I_gg": "mean_I_gg",
    "mean_I_tt": "mean_I_tt",
    "mean_I_gt": "mean_I_gt",
    "se_gamma": "se_gamma",
    "se_theta": "se_theta",
    "kappa_I": "kappa_I",
    "mean_det": "mean_det",
    "mean_log_det": "mean_log_det",
    "se_gamma_at_0": "se_gamma_at_0",
    "se_theta_at_0": "se_theta_at_0",
}


def prefixed_info_fields(fit: Dict, prefix: str, *, scrm_r: bool = True) -> Dict[str, float]:
    """Return {prefix+key: value} for Fisher SE / information scalars."""
    from analysis.fisher.info_se import l2_info_se_summary, scrm_r_info_se_summary

    summary_fn = scrm_r_info_se_summary if scrm_r else l2_info_se_summary
    info = summary_fn(fit)
    out: Dict[str, float] = {}
    for key in INFO_SCALAR_KEYS:
        out[f"{prefix}{key}"] = float(info[_INTERNAL_MAP[key]])
    return out


def has_info_fields(record: Dict) -> bool:
    return "info_r_kappa_I" in record and "info_r_mean_det" in record
