"""SCRM-r-SoftMin (conjunctive / soft noncompensatory):

  η_u = b_u − log( exp(−A_s γ) + exp(−R_r θ) )

= softmin(A_s γ, R_r θ) + b_u.  Same A/R freemap as SCRM-r; not nested.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from estimators.scrm_r.models_ar import SCRM_rSpec, channel_AR_ar
from estimators.scrm_r.spec import DesignBundle


class SCRM_rSoftMinSpec(SCRM_rSpec):
    """Soft-min channel combination; parameters identical to SCRM-r."""

    name = "SCRM-r_SoftMin"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.design_depends_on_beta = True

    def build_design(self, th0: np.ndarray, th1: np.ndarray) -> DesignBundle:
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
        b = beta[self.b_slice]
        # x = A γ, y = R θ; softmin = −log(e^{−x}+e^{−y})
        x = th0[:, None] * A_state[None, :]
        y = th1[:, None] * R_state[None, :]
        # stable logsumexp on (−x, −y)
        mx = np.maximum(-x, -y)
        # avoid −inf − (−inf)
        e1 = np.exp(-x - mx)
        e2 = np.exp(-y - mx)
        Z = e1 + e2
        softmin = -mx - np.log(Z)
        eta = b[None, :] + softmin

        w_x = e1 / Z  # ∂softmin/∂x
        w_y = e2 / Z  # ∂softmin/∂y

        jac = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        idx = np.arange(self.S)
        jac[:, idx, self.b_slice.start + idx] = 1.0

        # ∂η/∂A_s = w_x · γ
        coef_A = w_x * th0[:, None]
        for j in range(self.S):
            sj = int(self.s_vals[j]) - 1
            jac[:, j, self.A_slice.start + sj] = coef_A[:, j]

        coef_R = w_y * th1[:, None]
        for j in range(self.S):
            rk = int(self.r_index[j])
            jac[:, j, self.R_slice.start + rk] = coef_R[:, j]

        return np.clip(eta, -75.0, 75.0), jac


def make_scrm_r_softmin_specs(
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    *,
    r_soft_lambda: float = 0.0,
    r_soft_scale_by_P: bool = True,
) -> List[SCRM_rSoftMinSpec]:
    return [
        SCRM_rSoftMinSpec(
            int(m_design[i]),
            int(n_design[i]),
            state_design[i],
            r_soft_lambda=r_soft_lambda,
            r_soft_scale_by_P=r_soft_scale_by_P,
        )
        for i in range(len(m_design))
    ]


def init_softmin_from_scrm_r(
    sp: SCRM_rSoftMinSpec, ar_sp: SCRM_rSpec, ar_beta: np.ndarray
) -> np.ndarray:
    """Copy b,A,R; same layout as SCRM-r."""
    del sp  # same n_params / slices
    return np.asarray(ar_beta, dtype=np.float64).copy()
