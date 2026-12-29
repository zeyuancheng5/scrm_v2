"""Estimation protocol for Sim2 — imported by every runner, never duplicated.

All numbers below are read from the vendored estimator package
(``scrm_pkg/estimators/ar_em_protocol.py``) so the run can never drift away from
the protocol used in the empirical analysis.
"""
from __future__ import annotations

import hashlib
import os

from sim2 import backend as sim2_backend  # noqa: E402
from typing import Dict

import paths  # noqa: F401  (puts the vendored estimators on sys.path)

# Import order matters: ``ar_em_protocol`` pulls ``estimators.scrm_r.accelerate``,
# which triggers ``estimators/scrm_r/__init__.py`` -> ``fit_ar`` -> back into
# ``ar_em_protocol``.  Entering the cycle from the ``scrm_r`` side resolves it,
# from the protocol side it raises.  So load ``estimators.scrm_r`` first.
import estimators.scrm_r  # noqa: F401,E402

from estimators.ar_em_protocol import (  # noqa: E402
    K_COARSE,
    K_FINE,
    MAX_ITER_COARSE,
    MAX_ITER_FINE,
    MAX_ITER_SINGLE,
    MSTEP_MAXITER_COARSE,
    MSTEP_MAXITER_FINE,
    TOL_CHANGE,
    TOL_NLL,
)

# --- all four models : coarse-to-fine Gauss-Hermite, rho FIXED at 0 ----------
# The DGP draws (gamma, theta) from N(0, I_2), i.e. rho_true = 0
# (``config_sim2.DGP_RHO_TRUE``).  Every fitted model therefore fixes rho at 0
# instead of estimating it:
#
#   * the fitted model then has exactly the data-generating dependence structure,
#     so a rejection can only be about channel shape, not about a nuisance
#     correlation that is known to be absent;
#   * all four models carry the same q, so AIC/BIC/CAIC comparisons between the
#     SCRM family and the saturated 2D-NRM are not tilted by one extra parameter;
#   * this is also the estimator default (``est_cov=False`` in
#     ``estimators.scrm_r.fit_ar`` / ``estimators.scrm_h.fit_ar``) and the setting
#     used by the empirical S1-S6 package (``analysis/protocol/fit_suite.py``
#     never passes ``est_cov``).
#
# Freeing rho when rho_true = 0 is not harmless: on the local reference
# replication SCRM-h drifted to rho = -0.654 while the truth was 0, i.e. the
# nuisance correlation absorbed structural misfit.  Fixing it at the true value
# removes that failure mode.
SCRM_K_COARSE = K_COARSE                 # 11
SCRM_K_FINE = K_FINE                     # 31
SCRM_COARSE_TO_FINE = True
SCRM_MAX_ITER_COARSE = MAX_ITER_COARSE   # 30 (fixed, no convergence check)
SCRM_MAX_ITER_FINE = MAX_ITER_FINE       # 500
SCRM_TOL_CHANGE = TOL_CHANGE             # 1e-4
SCRM_TOL_NLL = TOL_NLL                   # 1e-8
SCRM_MSTEP_MAXITER = MSTEP_MAXITER_FINE  # 100 on 2026-08 request
SCRM_EST_COV = False                     # rho fixed at 0, matching DGP rho_true = 0
SCRM_COV_INIT = 0.0                      # the value rho is held at

# --- 2D-NRM (unrestricted) : same coarse-to-fine grid, rho fixed at 0 --------
NRM_K_COARSE = K_COARSE
NRM_K_FINE = K_FINE
NRM_COARSE_TO_FINE = True
NRM_MAX_ITER_COARSE = MAX_ITER_COARSE
NRM_MAX_ITER_FINE = 2000
NRM_TOL_CHANGE = TOL_CHANGE
NRM_TOL_NLL = TOL_NLL
NRM_MSTEP_MAXITER = MSTEP_MAXITER_FINE
NRM_EST_COV = False                      # orthogonal N(0, I_2): rho NOT estimated
NRM_COV_INIT = 0.0

# --- 数值后端：numba（默认）/ native-c / numpy -------------------------------
# 三档后端跑的是同一套 EM 算法，只是数值核不同：
#   numba     估算器里 @njit 编译的核（默认，装包即用，不需要编译器）
#   native-c  scrm_pkg/native/libscrm_native.*（服务器上 ./build_native.sh 编出来）
#   numpy     不用 numba 也不用 C 的纯 numpy 循环（慢约一个数量级，兜底用）
# 选择入口：命令行 --backend auto|numba|native-c|numpy，或环境变量 SIM2_BACKEND。
# 旧的 SIM2_NATIVE=0/1 仍然有效（0=auto，1=native-c）。
#
# 后端必须全量一致：3600 个 rep 只有在同一后端下才互相可比。但“后端”只影响
# 拟合，不影响数据生成（DGP 是纯 numpy 抽样），所以协议标识拆成两个：
#   ALGO_ID / DATA_PROTOCOL_ID  算法本身（K、tol、M 内层步数、rho=0）——写进数据 meta
#   PROTOCOL_ID                 算法 + 后端——写进每条拟合记录
# 这样换后端不用重新生成数据；换后端则旧拟合记录不会被复用，也不会被汇总进去。
BACKEND = sim2_backend.protocol_tag()

ALGO_ID = (
    f"Sim2|GH{K_COARSE}x{MAX_ITER_COARSE}->GH{K_FINE}x{MAX_ITER_FINE}"
    f"|NLL{TOL_NLL:g}|DPAR{TOL_CHANGE:g}|MSTEP{MSTEP_MAXITER_FINE}"
    f"|rho0_all4"
)

# Machine-readable protocol signature stored in every fit record so a resumed run
# can detect a changed protocol (including a changed backend) instead of silently
# mixing results.  ``rho0`` means "rho is fixed at 0 for every fitted model".
PROTOCOL_ID = f"{ALGO_ID}|backend={BACKEND}"

# What the generated data depends on: the algorithm, not the numeric kernel.
DATA_PROTOCOL_ID = ALGO_ID
FIT_BACKEND = BACKEND

# The three R models are fitted by mirt, so their records do not depend on which
# numeric kernel the *Python* models use.  Giving them their own protocol tag means
# switching --backend numba -> --backend native-c re-fits the four Python models and
# leaves the mirt records valid, instead of throwing away finished R fits.
FIT_PROTOCOL_R = f"{ALGO_ID}|backend=r-mirt"

PROTOCOL_DICT: Dict[str, object] = {
    "protocol_id": ALGO_ID,

    "scrm": {
        "K_coarse": SCRM_K_COARSE,
        "K_fine": SCRM_K_FINE,
        "coarse_to_fine": SCRM_COARSE_TO_FINE,
        "max_iter_coarse": SCRM_MAX_ITER_COARSE,
        "max_iter_fine": SCRM_MAX_ITER_FINE,
        "tol_change": SCRM_TOL_CHANGE,
        "tol_nll": SCRM_TOL_NLL,
        "mstep_maxiter": SCRM_MSTEP_MAXITER,
        "est_cov": SCRM_EST_COV,
        "cov_init": SCRM_COV_INIT,
        "accelerate": "none",
    },
    "2d_nrm": {
        "K_coarse": NRM_K_COARSE,
        "K_fine": NRM_K_FINE,
        "coarse_to_fine": NRM_COARSE_TO_FINE,
        "max_iter_coarse": NRM_MAX_ITER_COARSE,
        "max_iter_fine": NRM_MAX_ITER_FINE,
        "tol_change": NRM_TOL_CHANGE,
        "tol_nll": NRM_TOL_NLL,
        "mstep_maxiter": NRM_MSTEP_MAXITER,
        "est_cov": NRM_EST_COV,
        "cov_init": NRM_COV_INIT,
    },
}


def protocol_fingerprint() -> str:
    """Short hash of the protocol dict, used for resume compatibility checks."""
    payload = repr(sorted(PROTOCOL_DICT.items())).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=6).hexdigest()
