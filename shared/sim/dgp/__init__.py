"""Data-generating processes for linked simulations."""

from sim.dgp.dgp_scrm_h import simulate_scrm_h
from sim.dgp.dgp_scrm_r_ar import simulate_scrm_r
from sim.dgp.dgp_nrm import simulate_nrm

# Primary DGPs (SCRM-r / SCRM-h AR parameterization)
__all__ = ["simulate_scrm_r", "simulate_scrm_h", "simulate_nrm"]
