"""Shared defaults for linked sim–emp protocol (tweak here; runners import this)."""
from __future__ import annotations

from typing import Dict, List, Tuple

# Primary SCRM_r estimator
SCRM_R_RHO_NONNEG = True
SCRM_R_WARM_FROM_FREE = True

# Default comparison set for protocol.pipeline
DEFAULT_MODELS: Tuple[str, ...] = (
    "SCRM-r",
    "SCRM-h",
    "NRM",
    "GPCM_DI",
    "GPCM_SU",
    "GPCM_RP",
    "GPCM_PM",
    "GPCM_TF",
)

GPCM_METHODS: Tuple[str, ...] = ("DI", "SU", "RP", "PM", "TF")

# Emp units
EMP_UNITS: Dict[str, str] = {
    "Unit1": "short_14",
    "Unit2": "short_10",
}

# Full n–m grid
NM_GRID: List[Tuple[int, int]] = [
    (4, 2),
    (4, 3),
    (5, 2),
    (5, 3),
    (5, 4),
    (6, 2),
    (6, 3),
    (6, 4),
]

# Focused grid for the computationally intensive S5/S6 studies.
FOCUSED_NM_GRID: Tuple[Tuple[int, int], ...] = (
    (4, 2),
    (4, 3),
    (5, 3),
    (6, 2),
)

# Smoke defaults (fast; not for paper)
SMOKE_P = 80
SMOKE_N = 6
SMOKE_NM = (4, 2)
SMOKE_RHO = 0.0
SMOKE_SEED = 42

# mirt work dir prefix under output/
MIRT_WORKDIR_NAME = "mirt_tmp"

# --- Study 1: dense recovery (L0 only); see spec §1 ---
S1_N_LIST: Tuple[int, ...] = (10, 20, 30)
S1_P_LIST: Tuple[int, ...] = (500, 1000, 3000)
S1_R_PER_CELL: int = 100
S1_EMPTY_MAX: float = 0.005  # L0: reject draws above this empty_rate
S1_MAX_GEN_PER_REP: int = 500  # max generation attempts per rep slot

# --- Study 2: sparse layers; see spec §2 ---
S2_PROBE_N_LIST: Tuple[int, ...] = (10, 20, 30)
S2_PROBE_P_LIST: Tuple[int, ...] = (500, 1000, 3000)
S2_PROBE_R: int = 500

S2_SPARSE_NM: Tuple[Tuple[int, int], ...] = ((5, 4), (6, 2), (6, 3), (6, 4))
S2_RECOVERY_N: int = 20
S2_RECOVERY_P: int = 500
S2_LAYER_QUOTA: int = 100
S2_MAX_GEN_PER_CELL: int = 12_000

# --- Study 3: model selection (emp-calibrated); see spec §3 ---
S3_P_LIST: Tuple[int, ...] = (1000, 3000)
S3_P: int = 3000  # legacy alias; prefer S3_P_LIST
S3_R: int = 100
S3_UNITS: Tuple[str, ...] = ("Unit1", "Unit2")
# Truth labels match the 5-model IC pool; defined in sim.common.s3_selection.
S3_IC_POOL: int = 5

# --- s/r channel levels (shared S3+ / S4+); person layer ρ ≡ 0; 3×3 factorial ---
CHANNEL_KAPPA_LEVELS: Tuple[float, ...] = (1.0, 0.5, 0.01)

# --- ChannelPlus: shared raw data for S3+ (fit) and S4+ (protocol) ---
CHANNEL_PLUS_N: int = 20
CHANNEL_PLUS_P: int = 1000
CHANNEL_PLUS_R: int = 100
CHANNEL_PLUS_NM: Tuple[Tuple[int, int], ...] = FOCUSED_NM_GRID

# Legacy aliases (same grid / κ levels)
S3PLUS_P: int = CHANNEL_PLUS_P
S3PLUS_R: int = CHANNEL_PLUS_R
S3PLUS_KAPPA_S_LIST: Tuple[float, ...] = CHANNEL_KAPPA_LEVELS
S3PLUS_KAPPA_R_LIST: Tuple[float, ...] = CHANNEL_KAPPA_LEVELS
S4PLUS_N: int = CHANNEL_PLUS_N
S4PLUS_P: int = CHANNEL_PLUS_P
S4PLUS_R: int = CHANNEL_PLUS_R
S4PLUS_KAPPA_S_LIST: Tuple[float, ...] = CHANNEL_KAPPA_LEVELS
S4PLUS_KAPPA_R_LIST: Tuple[float, ...] = CHANNEL_KAPPA_LEVELS

# --- Study 4: construct validity; see spec §4 ---
S4_N: int = 20
S4_P: int = 1000
S4_R: int = 100

# --- Study 6: person ρ × key proportion (nm); see spec / run_study6_rho_nm ---
# Focused four-cell grid; DGP = simulate_scrm_r + S1_EMPTY_MAX L0 filter.
S6_NM: Tuple[Tuple[int, int], ...] = FOCUSED_NM_GRID
S6_RHO_TRUE: Tuple[float, ...] = (0.0, 0.3)
S6_N: int = 20
S6_P: int = 1000
S6_R: int = 100
# M1 (free rho): one independently initialized start at rho=0.
SCRM_M1_INITIAL_ATTEMPTS: int = 1
SCRM_M1_MAX_ATTEMPTS: int = 1
S6_M1_MAX_ATTEMPTS: int = SCRM_M1_MAX_ATTEMPTS  # legacy alias

# --- Study 7: sensitivity to within-item monotonicity violations ---
S7_NM: Tuple[int, int] = (4, 2)
S7_N: int = 20
S7_P: int = 1000
S7_R: int = 100
S7_CONDITIONS: Tuple[str, ...] = (
    "monotone",
    "s_local_reversal",
    "r_local_reversal",
)

# Parallel workers (override with env SIM_WORKERS).
# BLAS is pinned to 1 thread/process via blas_guard (import paths or sim.* first).
SIM_WORKERS_DEFAULT: int = 0  # 0 = use runner default (1 for fit-heavy studies)


def homogeneous_design(n_items: int, m: int, n: int):
    """Build m/n/state designs for N identical items."""
    from estimators.scrm_r.data import state_builder

    states = state_builder(m, n)
    return (
        [m] * n_items,
        [n] * n_items,
        [list(states) for _ in range(n_items)],
    )
