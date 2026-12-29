"""Standalone SCRM-r MML-EM estimator for SATA-MAMC (s,h) multinomial IRT."""

from estimators.scrm_r.data import load_empirical, slice_unit, state_builder
from estimators.scrm_r.fisher import eap_posterior_sd, item_fisher, test_fisher
from estimators.scrm_r.fit import fit_scrm_r, fit_scrm_r_fast, fit_scrm_r_multistart, project_rho_nonneg
from estimators.scrm_r.fit_ar import fit_scrm_r_ar
from estimators.scrm_r.models import SCRM_rSpec, make_scrm_r_specs

__all__ = [
    "fit_scrm_r",
    "fit_scrm_r_fast",
    "fit_scrm_r_multistart",
    "fit_scrm_r_ar",
    "project_rho_nonneg",
    "SCRM-rSpec",
    "make_scrm_r_specs",
    "load_empirical",
    "slice_unit",
    "state_builder",
    "item_fisher",
    "test_fisher",
    "eap_posterior_sd",
]
