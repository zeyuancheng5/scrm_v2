"""SCRM-h: direct monotone sum-zero A_s, C_h + sum-zero b."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from estimators.ar_em_protocol import AR_INCREMENT_INIT
from estimators.scrm_h.reparam_ar import build_freemap_ar, extract_deltas, init_monotone_sumzero_channel
from estimators.scrm_h.spec import DesignBundle, ItemModelSpec, SpecMeta, response_state_counts


class SCRM_hSpec(ItemModelSpec):
    """
    η_u = b_u + A_s γ + C_h θ  (Add on s and h).

    Per item:
      - b_u: Σ_u b_u = 0
      - A_s for s=1..n: monotone non-decreasing, Σ_s A_s = 0
      - C_h for h=0..m: monotone non-decreasing, Σ_h C_h = 0
    """

    name = "SCRM-h"

    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name="SCRM-h", m=m, n=n, states=states)
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals

        self.n_b = self.S
        self.n_a = self.n
        self.n_c = self.m + 1
        self.n_params = self.n_b + self.n_a + self.n_c
        self.b_slice = slice(0, self.n_b)
        self.A_slice = slice(self.n_b, self.n_b + self.n_a)
        self.C_slice = slice(self.n_b + self.n_a, self.n_params)

        self.param_names = (
            [f"b_{s}-{h}" for s, h in self.states]
            + [f"A_s{s}" for s in range(1, self.n + 1)]
            + [f"C_h{h}" for h in range(self.m + 1)]
        )
        self.design_depends_on_beta = False

    def build_design(self, th0: np.ndarray, th1: np.ndarray) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        idx = np.arange(self.S)
        X[:, idx, self.b_slice.start + idx] = 1.0
        for j in range(self.S):
            sj = int(self.s_vals[j]) - 1
            hj = int(self.h_vals[j])
            X[:, j, self.A_slice.start + sj] = th0
            X[:, j, self.C_slice.start + hj] = th1
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        return [(None, None)] * self.n_params

    def constraints(self) -> List[Dict[str, Any]]:
        c_b = np.zeros(self.n_params)
        c_b[self.b_slice] = 1.0
        return [{"type": "eq", "fun": lambda p, c=c_b: float(c @ p), "jac": lambda p, c=c_b: c}]

    def n_free(self) -> int:
        return (self.S - 1) + max(self.n_a - 1, 0) + max(self.n_c - 1, 0)

    def build_freemap(self):
        return build_freemap_ar(self)

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        counts = response_state_counts(self.S, response)
        std = max(float(counts.std(ddof=1)), 1.0)
        b = ((counts - counts.mean()) / std) * kickoff_point
        b = b - b.mean()
        beta = np.zeros(self.n_params, dtype=np.float64)
        beta[self.b_slice] = b
        if self.n_a >= 2:
            beta[self.A_slice] = init_monotone_sumzero_channel(self.n_a, AR_INCREMENT_INIT)
        if self.n_c >= 2:
            beta[self.C_slice] = init_monotone_sumzero_channel(self.n_c, AR_INCREMENT_INIT)
        return beta

    def channel_curves(self, beta: np.ndarray) -> Dict[str, np.ndarray]:
        A = np.asarray(beta[self.A_slice], dtype=np.float64)
        C = np.asarray(beta[self.C_slice], dtype=np.float64)
        return {
            "s_grid": np.arange(1, self.n + 1),
            "A_s": A.copy(),
            "h_grid": np.arange(self.m + 1),
            "C_h": C.copy(),
            "a_gaps": extract_deltas(A),
            "c_gaps": extract_deltas(C),
        }


def make_scrm_h_specs(
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
) -> List[SCRM_hSpec]:
    return [
        SCRM_hSpec(int(m_design[i]), int(n_design[i]), state_design[i])
        for i in range(len(m_design))
    ]


def channel_AC_ar(spec: SCRM_hSpec, beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Map item-level A_s, C_h curves to per-state loadings."""
    beta = np.asarray(beta, dtype=np.float64)
    Alev = beta[spec.A_slice]
    Clev = beta[spec.C_slice]
    A = Alev[spec.s_vals - 1]
    C = Clev[spec.h_vals]
    return A, C
