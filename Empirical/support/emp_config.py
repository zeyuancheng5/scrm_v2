from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = ROOT.parents[1]
SOURCE_PROJECT = PACKAGE_ROOT / "shared"
DATA_ROOT = PACKAGE_ROOT / "private_output" / "data"
OUTPUT_ROOT = PACKAGE_ROOT / "private_output" / "generated"
STAN_ROOT = PACKAGE_ROOT / "Supp3" / "option_models" / "stan"

UNITS = ("Unit1", "Unit2")
AGGREGATED_MODELS = (
    "SCRM_free",
    "SCRM_rho0",
    "SCRM-h_free",
    "SCRM-h_rho0",
    "NRM",
    "SCRM_Interact_free",
    "SCRM_Interact_rho0",
)
MODELS = (*AGGREGATED_MODELS, "MRM")
CORE_MODELS = (
    "SCRM_free",
    "SCRM_rho0",
    "SCRM-h_free",
    "SCRM-h_rho0",
    "NRM",
)

K_COARSE = 11
MAX_ITER_COARSE = 30
K_FINE = 31
MAX_ITER_FINE = 500
PARAMETER_TOLERANCE = 1e-4

MRM_CHAINS = 2
MRM_ITER = 1000
MRM_WARMUP = 500
MRM_SEED = 20260825

DISPLAY_NAMES = {
    "SCRM_free": "SCRM (free rho)",
    "SCRM_rho0": "SCRM (rho=0)",
    "SCRM-h_free": "SCRM-h (free rho)",
    "SCRM-h_rho0": "SCRM-h (rho=0)",
    "NRM": "NRM",
    "SCRM_Interact_free": "SCRM interaction (free rho)",
    "SCRM_Interact_rho0": "SCRM interaction (rho=0)",
    "MRM": "MRM",
}
