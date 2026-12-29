"""Empirical and method diagnostics."""

from analysis.diagnostics.factor_int import (
    run_factor_int_study,
    run_factor_int_unit,
    run_int_softmin_study,
    run_int_softmin_unit,
)
from analysis.diagnostics.multistart import run_multistart_diag, save_multistart_bundle
from analysis.diagnostics.option_dependence import run_option_dependence
from analysis.diagnostics.q3 import analyze_unit_q3, run_units
from analysis.diagnostics.scf import run_unit_scf, scf_sr_scrm_r

__all__ = [
    "run_unit_scf",
    "scf_sr_scrm_r",
    "run_units",
    "analyze_unit_q3",
    "run_multistart_diag",
    "save_multistart_bundle",
    "run_factor_int_study",
    "run_factor_int_unit",
    "run_int_softmin_study",
    "run_int_softmin_unit",
    "run_option_dependence",
]
