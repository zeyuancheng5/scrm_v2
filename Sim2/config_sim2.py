"""Simulation 2 (channel strength) run configuration — the single place to edit.

Frozen design (2026-12 revision, matches the manuscript):

* Design ``n-m`` in {(4,2), (4,3), (5,3), (6,2)} — the four homogeneous item
  structures named in the manuscript's Simulation 2 design (20 items, 1000
  examinees each).  Answer-state counts per item are 8, 7, 11 and 14, so -2LL
  is only comparable *within* a structure; every summary table groups by
  structure as well as by kappa cell.
* Channel strength is the *complete* 4 x 4 factorial over
  kappa in {0.01, 0.5, 1, 3} for each channel (16 cells).  The first nine cells
  are the earlier directed cross (one channel moved at a time plus the kappa = 3
  extrapolation cells); the remaining seven fill in the corners so every row and
  every column of the figure has all four points.  The nine original cells keep
  their indices, so ``--cells 0 1 2`` still means what it meant before and their
  seeds are unchanged.
* 100 replications per (structure x kappa) cell => 4 x 16 x 100 = 6400 data sets,
  7 models each => 44800 fits.
* Data-generating process is UNCHANGED from the earlier S5 / ChannelPlus study
  (see ``sim2/dgp/scrm_r_channels.py``): every channel increment is drawn
  i.i.d. ``U(0.3, 1.5)``, item ``b`` is ``N(0,1) * U(0.5, 1.5)`` and centered,
  person layer has rho = 0.  What changed is only the allowed range of kappa:
  the old code clipped kappa into ``[0, 1]`` (attenuation only), which silently
  turned every kappa > 1 into kappa = 1.  Extrapolation cells need kappa > 1,
  so the clip ceiling is now ``KAPPA_MAX``.
"""
from __future__ import annotations

from typing import Dict, Tuple

# ---------------------------------------------------------------- data design
N_ITEMS: int = 20          # items per test
P_PERSONS: int = 1000      # examinees per replication
NM_CELLS: Tuple[Tuple[int, int], ...] = (           # (n options, m correct)
    (4, 2),
    (4, 3),
    (5, 3),
    (6, 2),
)
R_REPS: int = 100          # replications per kappa cell

# Complete 4 x 4 kappa factorial: (kappa_s, kappa_r) with each channel in
# {0.01, 0.5, 1, 3}.  Indices 0-8 are the original directed cross and must keep
# their positions (docs and ``--cells`` refer to them); indices 9-15 fill the
# seven missing corners so each kappa_s column and each kappa_r row of the
# figure is complete.
KAPPA_CELLS: Tuple[Tuple[float, float], ...] = (
    # --- original nine (unchanged order) --------------------------------------
    (0.01, 1.0),   # 0  s channel nearly off -> r channel carries everything
    (0.5, 1.0),    # 1  s attenuated
    (1.0, 1.0),    # 2  both channels at full strength
    (1.0, 0.5),    # 3  r attenuated
    (1.0, 0.01),   # 4  r channel nearly off -> s channel carries everything
    (3.0, 0.5),    # 5  s extrapolated x3, r attenuated
    (0.5, 3.0),    # 6  r extrapolated x3, s attenuated
    (3.0, 1.0),    # 7  s extrapolated x3
    (1.0, 3.0),    # 8  r extrapolated x3
    # --- seven corners added to complete the 4 x 4 ---------------------------
    (0.01, 0.01),  # 9  both channels nearly off
    (0.01, 0.5),   # 10 s nearly off, r attenuated
    (0.01, 3.0),   # 11 s nearly off, r extrapolated
    (0.5, 0.01),   # 12 s attenuated, r nearly off
    (0.5, 0.5),    # 13 both attenuated
    (3.0, 0.01),   # 14 s extrapolated, r nearly off
    (3.0, 3.0),    # 15 both extrapolated
)

# Which cells THIS package run covers.  The 2026-12 re-run already produced the
# original nine cells (they are back from the server and stored under
# ``received_20261203``), so this package only fills in the seven missing corners
# and the two runs are merged on (structure, kappa cell, rep, model) afterwards.
#
# Indices refer to KAPPA_CELLS.  Set to ``tuple(range(len(KAPPA_CELLS)))`` for a
# from-scratch run of the complete 4 x 4 design.
KAPPA_CELLS_RUN: Tuple[int, ...] = tuple(range(16))

# ---------------------------------------------------------------- DGP constants
# Do NOT change: these reproduce the published 4-2 simulation exactly.
DGP_DELTA_LO: float = 0.3
DGP_DELTA_HI: float = 1.5
DGP_B_SCALE_LO: float = 0.5
DGP_B_SCALE_HI: float = 1.5
DGP_RHO_TRUE: float = 0.0

# Highest kappa the generator will accept.  kappa <= 1 attenuates the drawn
# channel, kappa > 1 amplifies it.  Set high enough for extrapolation cells.
KAPPA_MAX: float = 10.0

# ---------------------------------------------------------------- estimated models
# Four models are fitted by this package's own EM code (numpy / numba / C kernel),
# three by R's `mirt`, exactly as in the published Sim2.
#
#   PY_MODELS  two-dimensional SCRM family plus the saturated 2D-NRM competitor
#   R_MODELS   the classical unidimensional models, each on its own recoding of the
#              same combinatorial response (see sim2/scores.py):
#                NRM      nominal on the raw response index
#                DI-2PL   2PL on the dichotomous (all-or-nothing) score
#                TF-GPCM  GPCM on the multiple true/false score 2h - s + (n - m)
#
# Order matters only for reading logs; every stage treats the two groups
# independently, so R being unavailable cannot block the Python fits.
PY_MODELS: Tuple[str, ...] = (
    "SCRM",
    "SCRM-h",
    "SCRM-Linear",
    "2D-NRM(unr)",
)
R_MODELS: Tuple[str, ...] = (
    "NRM",
    "DI-2PL",
    "TF-GPCM",
)
MODELS: Tuple[str, ...] = PY_MODELS + R_MODELS

# Seconds to wait for one mirt fit before declaring the worker stuck.  A nominal
# model on 14 states x 20 items x 1000 people converges in well under a minute; the
# generous default only exists so a pathological replication gets an error record
# instead of silently holding a worker forever.
R_FIT_TIMEOUT: float = 900.0

# Model families whose E/M step could be replaced by the C kernel.  Sim2 runs
# the pure-Python estimator for every model so all replications share one
# backend; see README_SERVER.md ("为什么 Sim2 不带 C 后端").
USE_NATIVE: bool = False

# ---------------------------------------------------------------- storage
RESPONSE_DTYPE = "int16"   # raw response indices are 0..S-1 (S <= 30 here)


def nm_tag(n: int, m: int) -> str:
    return f"{int(n)}-{int(m)}"


def kappa_tag(k: float) -> str:
    """Directory-safe tag: 0.01 -> '0.01', 0.5 -> '0.5', 1.0 -> '1', 3.0 -> '3'."""
    s = f"{float(k):.4f}".rstrip("0").rstrip(".")
    return s if s else "0"


def kappa_cell_tag(kappa_s: float, kappa_r: float) -> str:
    return f"kappa_s{kappa_tag(kappa_s)}_kappa_r{kappa_tag(kappa_r)}"


def run_kappa_cells() -> Tuple[Tuple[float, float], ...]:
    """The (kappa_s, kappa_r) cells this run actually generates and fits."""
    return tuple(KAPPA_CELLS[i] for i in KAPPA_CELLS_RUN)


def n_jobs_run(
    *,
    nm_cells=NM_CELLS,
    reps: int = R_REPS,
) -> int:
    """Data sets in *this* run (7 cells), not in the full 4 x 4 design."""
    return len(nm_cells) * len(KAPPA_CELLS_RUN) * int(reps)


def grid_plan(
    *,
    nm_cells=NM_CELLS,
    kappa_cells=KAPPA_CELLS,
    reps: int = R_REPS,
) -> Dict[str, object]:
    return {
        "nm_cells": tuple((int(n), int(m)) for n, m in nm_cells),
        "kappa_cells": tuple((float(a), float(b)) for a, b in kappa_cells),
        "reps": int(reps),
    }


def n_jobs(
    *,
    nm_cells=NM_CELLS,
    kappa_cells=KAPPA_CELLS,
    reps: int = R_REPS,
) -> int:
    return len(nm_cells) * len(kappa_cells) * int(reps)
