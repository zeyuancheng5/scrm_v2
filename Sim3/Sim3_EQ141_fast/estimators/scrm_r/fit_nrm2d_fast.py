"""C++-accelerated MML-EM for Unrestricted 2D-NRM using damped Newton-Raphson M-step."""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import numpy as np

from estimators.ar_em_protocol import KICKOFF_POINT, MAX_ITER_SINGLE, TOL_CHANGE
from estimators.scrm_r.models_nrm2d import make_nrm2d_unrestricted_specs
from estimators.scrm_r.quadrature import ghnodes_2d

_SO_PATH = Path(__file__).with_name("nrm2d_em.so")
_LIB = ctypes.CDLL(str(_SO_PATH))
_LIB.run_nrm2d_em_c.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    ctypes.c_double, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
    np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
]
_LIB.run_nrm2d_em_c.restype = None


def _unpack_free(u: np.ndarray, S: int, fix_a2_0: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = S - 1
    b = np.empty(S, dtype=np.float64)
    a1 = np.empty(S, dtype=np.float64)
    a2 = np.empty(S, dtype=np.float64)
    b[:m] = u[:m]
    b[m] = -np.sum(b[:m])
    a1[:m] = u[m:2 * m]
    a1[m] = -np.sum(a1[:m])
    if fix_a2_0 and S >= 2:
        a2[0] = 0.0
        a2[1:m] = u[2 * m:]
        a2[m] = -np.sum(a2[:m])
    else:
        a2[:m] = u[2 * m:]
        a2[m] = -np.sum(a2[:m])
    return b, a1, a2


def _pack_free(beta: np.ndarray, S: int, fix_a2_0: bool) -> np.ndarray:
    m = S - 1
    b_part = beta[:m]
    a1_part = beta[S:S + m]
    if fix_a2_0 and S >= 2:
        a2_part = beta[2 * S + 1:2 * S + m]
    else:
        a2_part = beta[2 * S:2 * S + m]
    return np.concatenate([b_part, a1_part, a2_part])


def fit_nrm2d_unrestricted_fast(
    P: int,
    N: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence,
    response_index: np.ndarray,
    *,
    K_fine: int = 31,
    kickoff_point: float = KICKOFF_POINT,
    max_iter_single: int = MAX_ITER_SINGLE,
    tol_change_fine: float = TOL_CHANGE,
    max_newton: int = 8,
) -> Dict[str, Any]:
    resp_c = np.ascontiguousarray(response_index, dtype=np.int32)
    P_obs, N_obs = resp_c.shape
    assert P_obs == P and N_obs == N
    specs = make_nrm2d_unrestricted_specs(m_design, n_design, state_design)
    (th0, th1), weight = ghnodes_2d(cov=0.0, K=int(K_fine))
    th0 = np.ascontiguousarray(th0, dtype=np.float64)
    th1 = np.ascontiguousarray(th1, dtype=np.float64)
    log_w = np.ascontiguousarray(np.log(np.maximum(weight, 1e-300)), dtype=np.float64)
    Q = int(th0.shape[0])

    S_arr = np.array([sp.S for sp in specs], dtype=np.int32)
    fix_arr = np.array([1 if sp.fix_a2_0 else 0 for sp in specs], dtype=np.int32)

    u_list = [_pack_free(sp.init_param(resp_c[:, i], kickoff_point), sp.S, sp.fix_a2_0) for i, sp in enumerate(specs)]
    u_offsets = np.zeros(N + 1, dtype=np.int32)
    for i, u in enumerate(u_list):
        u_offsets[i + 1] = u_offsets[i] + len(u)
    u_all = np.ascontiguousarray(np.concatenate(u_list), dtype=np.float64)

    out_ll = ctypes.c_double(0.0)
    out_iter = ctypes.c_int(0)
    out_conv = ctypes.c_int(0)
    theta_s = np.zeros(P, dtype=np.float64)
    theta_h = np.zeros(P, dtype=np.float64)

    _LIB.run_nrm2d_em_c(
        int(P), int(N), Q,
        resp_c, S_arr, fix_arr, u_offsets,
        th0, th1, log_w, u_all,
        float(tol_change_fine), int(max_iter_single), int(max_newton),
        ctypes.byref(out_ll), ctypes.byref(out_iter), ctypes.byref(out_conv),
        theta_s, theta_h,
    )

    u_out = [u_all[u_offsets[i]:u_offsets[i + 1]].copy() for i in range(N)]
    mml_LL = float(out_ll.value)
    itertime = int(out_iter.value)
    converged = bool(out_conv.value)
    param_count = int(u_offsets[N])
    neg2ll = float(-2.0 * mml_LL)

    modelfit = {
        "LogLik": mml_LL,
        "-2LL": neg2ll,
        "AIC": neg2ll + 2.0 * param_count,
        "BIC": neg2ll + param_count * float(np.log(P)),
        "CAIC": neg2ll + param_count * (float(np.log(P)) + 1.0),
        "param_count": param_count,
        "converged": converged,
        "stop_reason": "param_stable" if converged else "max_iter",
    }
    return {
        "params": u_out,
        "specs": specs,
        "model": "2D-NRM (unrestricted)",
        "modelfit": modelfit,
        "cov_est": 0.0,
        "theta_s": theta_s,
        "theta_h": theta_h,
        "technical": {"itertime": itertime, "converged": converged, "stop_reason": modelfit["stop_reason"]},
    }
