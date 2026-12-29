"""SCRM-r-Int: η = b + A_s γ + R_r θ + W · A_s · R_r · γ · θ.

Plain W·γ·θ is state-invariant and unidentified under softmax; the A·R-scaled
form (same as SCRM-h AddR-ω) is nested at W=0 and identifiable.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from estimators.ar_em_protocol import AR_INCREMENT_INIT
from estimators.scrm_r.models_ar import SCRM_rSpec, channel_AR_ar
from estimators.scrm_r.reparam_ar import extract_deltas, init_monotone_sumzero_channel
from estimators.scrm_r.reparam_ar_int import build_freemap_ar_int
from estimators.scrm_r.spec import DesignBundle, response_state_counts


class SCRM_rIntSpec(SCRM_rSpec):
    """SCRM-r plus per-item scalar interaction W on A_s R_r γ θ."""

    name = "SCRM-r_Int"

    def __init__(
        self,
        m: int,
        n: int,
        states: Sequence[Tuple[int, int]],
        *,
        r_soft_lambda: float = 0.0,
        r_soft_scale_by_P: bool = True,
    ):
        super().__init__(
            m, n, states, r_soft_lambda=r_soft_lambda, r_soft_scale_by_P=r_soft_scale_by_P
        )
        self.W_slice = slice(self.n_params, self.n_params + 1)
        self.n_params = self.n_params + 1
        self.param_names = list(self.param_names) + ["W"]
        self.design_depends_on_beta = True

    def build_design(self, th0: np.ndarray, th1: np.ndarray) -> DesignBundle:
        # Placeholder only; EM uses eta_and_jac when design_depends_on_beta.
        K = th0.shape[0]
        return DesignBundle(
            X=np.zeros((K, self.S, self.n_params), dtype=np.float64),
            offset=np.zeros((K, self.S), dtype=np.float64),
        )

    def eta_and_jac(
        self, th0: np.ndarray, th1: np.ndarray, beta: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        beta = np.asarray(beta, dtype=np.float64)
        K = int(th0.shape[0])
        A_state, R_state = channel_AR_ar(self, beta)
        W = float(beta[self.W_slice.start])
        b = beta[self.b_slice]
        gt = (th0 * th1)[:, None]
        eta = (
            b[None, :]
            + th0[:, None] * A_state[None, :]
            + th1[:, None] * R_state[None, :]
            + W * gt * (A_state * R_state)[None, :]
        )
        jac = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        idx = np.arange(self.S)
        jac[:, idx, self.b_slice.start + idx] = 1.0

        # ∂η/∂A_s = γ + W·θ·γ·R  (accumulate onto level s)
        coef_A = th0[:, None] + W * gt * R_state[None, :]
        for j in range(self.S):
            sj = int(self.s_vals[j]) - 1
            jac[:, j, self.A_slice.start + sj] = coef_A[:, j]

        # ∂η/∂R_r = θ + W·θ·γ·A
        coef_R = th1[:, None] + W * gt * A_state[None, :]
        for j in range(self.S):
            rk = int(self.r_index[j])
            jac[:, j, self.R_slice.start + rk] = coef_R[:, j]

        jac[:, :, self.W_slice.start] = gt * (A_state * R_state)[None, :]
        return np.clip(eta, -75.0, 75.0), jac

    def n_free(self) -> int:
        return super().n_free() + 1

    def build_freemap(self):
        return build_freemap_ar_int(self)

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        counts = response_state_counts(self.S, response)
        std = max(float(counts.std(ddof=1)), 1.0)
        b = ((counts - counts.mean()) / std) * kickoff_point
        b = b - b.mean()
        beta = np.zeros(self.n_params, dtype=np.float64)
        beta[self.b_slice] = b
        if self.n_a >= 2:
            beta[self.A_slice] = init_monotone_sumzero_channel(self.n_a, AR_INCREMENT_INIT)
        if self.n_r >= 2:
            beta[self.R_slice] = init_monotone_sumzero_channel(self.n_r, AR_INCREMENT_INIT)
        beta[self.W_slice.start] = 0.0
        return beta

    def channel_curves(self, beta: np.ndarray) -> Dict[str, np.ndarray]:
        out = super().channel_curves(beta)
        out["W"] = np.array([float(beta[self.W_slice.start])], dtype=np.float64)
        return out


def make_scrm_r_int_specs(
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    *,
    r_soft_lambda: float = 0.0,
    r_soft_scale_by_P: bool = True,
) -> List[SCRM_rIntSpec]:
    return [
        SCRM_rIntSpec(
            int(m_design[i]),
            int(n_design[i]),
            state_design[i],
            r_soft_lambda=r_soft_lambda,
            r_soft_scale_by_P=r_soft_scale_by_P,
        )
        for i in range(len(m_design))
    ]


def init_int_from_scrm_r(
    sp: SCRM_rIntSpec, ar_sp: SCRM_rSpec, ar_beta: np.ndarray
) -> np.ndarray:
    """Warm-start: copy b,A,R from SCRM-r; W=0."""
    beta = np.zeros(sp.n_params, dtype=np.float64)
    ar_beta = np.asarray(ar_beta, dtype=np.float64)
    beta[sp.b_slice] = ar_beta[ar_sp.b_slice]
    beta[sp.A_slice] = ar_beta[ar_sp.A_slice]
    beta[sp.R_slice] = ar_beta[ar_sp.R_slice]
    beta[sp.W_slice.start] = 0.0
    return beta
