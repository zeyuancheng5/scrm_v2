"""
Shared MML-EM protocol for SCRM-r / SCRM-h (direct monotone sum-zero A/R or A/C).

Both models use the same fine-stage stopping rules, Ramsay acceleration, and
init policy (frequency b + equal monotone-sumzero increments for A/R).
SCRM-r additionally runs a coarse K warm-start because benchmarks show it
avoids shallow local optima; SCRM-h stays single-stage K=21.
"""
from __future__ import annotations

from estimators.scrm_r.accelerate import normalize_accel_mode

# Gauss–Hermite quadrature (per dimension; 2D uses K^2 nodes)
K_COARSE = 11
K_FINE = 31

# EM stopping
TOL_NLL = 1e-8
TOL_CHANGE = 1e-4
STABLE_ITER = 1
STABLE_MIN_HITS = 1
REQUIRE_BOTH_CRITERIA = False

# Coarse stage — SCRM_r only
MAX_ITER_COARSE = 30
# No convergence check is evaluated during the fixed 30-iteration coarse stage.
PROTECT_COARSE = MAX_ITER_COARSE
MSTEP_MAXITER_COARSE = 100

# Fine / single stage — SCRM_h default; SCRM_r second stage
MAX_ITER_FINE = 500
MAX_ITER_SINGLE = 500  # K=31 single stage for nested free-rho fits
MAX_ITER_FINE_EST_COV = 500
MAX_ITER_SINGLE_EST_COV = 500
PROTECT_FINE = 0
# Inner M-step (per-item L-BFGS-B) iteration cap, set to 100 on 2026-08 request.
# Rationale: the scan in Empirical_Analysis/output/mstep_maxiter_scan.csv shows
# 100 -> 300 changes nothing at all (bit-identical item parameters), because the
# inner solver satisfies ftol=1e-10 well inside 100 iterations. Raising it further
# only costs time. 50 -> 100 does change item parameters (see the same table).
MSTEP_MAXITER_FINE = 100

# Ramsay (1975) EM extrapolation — disabled project-wide (plain EM only)
ACCELERATE = "none"
ACCEL_MIN_ITER = 15

# Item-parameter init (see models_ar.init_param)
KICKOFF_POINT = 0.01
# Default positive increment for each step in monotone sum-zero A/R (EM init).
AR_INCREMENT_INIT = 0.5
AR_GAP_INIT = AR_INCREMENT_INIT  # legacy alias; not the old a/ρ gap parameterization


def normalize_accel(accelerate: str | None) -> str:
    return normalize_accel_mode(accelerate)


def nested_reference_snapshot(pack: dict) -> dict:
    """Fixed-ρ warm-start snapshot for dual reporting / nested IC."""
    mf = dict(pack["modelfit"])
    return {
        "cov_est": float(pack.get("cov_est", 0.0)),
        "modelfit": mf,
        "LogLik": float(mf["LogLik"]),
        "neg2LL": float(mf["-2LL"]),
        "AIC": float(mf["AIC"]),
        "BIC": float(mf["BIC"]),
        "CAIC": float(mf["CAIC"]),
        "param_count": int(mf["param_count"]),
        "converged": bool(mf.get("converged", False)),
        "stop_reason": str(mf.get("stop_reason", "")),
    }
