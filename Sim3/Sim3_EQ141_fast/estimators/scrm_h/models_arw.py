"""SCRM-hw: SCRM-h channels with within-s demeaned C for the θ loading.

Structural C_h is the same monotone sum-zero ladder as SCRM-h (interpretable),
but the design uses

  L_{s,h} = C_h - mean_{h' ∈ s} C_{h'}

so θ only sees within-s contrasts; cross-s “height” is left to A_s γ (and b).
Singleton-s blocks have L≡0.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from estimators.ar_em_protocol import AR_INCREMENT_INIT
from estimators.scrm_h.reparam_ar import build_freemap_ar, extract_deltas, init_monotone_sumzero_channel
from estimators.scrm_h.spec import DesignBundle, ItemModelSpec, SpecMeta, response_state_counts


class SCRM_hwSpec(ItemModelSpec):
    name = "SCRM-hw"

    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name="SCRM-hw", m=m, n=n, states=states)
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

        # M[j, k] = ∂L_j / ∂C_k  (design weights for θ·C)
        self.M_LC = self._build_within_s_demean_map()

        self.param_names = (
            [f"b_{s}-{h}" for s, h in self.states]
            + [f"A_s{s}" for s in range(1, self.n + 1)]
            + [f"C_h{h}" for h in range(self.m + 1)]
        )
        self.design_depends_on_beta = False

    def _build_within_s_demean_map(self) -> np.ndarray:
        """M shape (S, n_c): L = M @ C."""
        S, nc = self.S, self.n_c
        M = np.zeros((S, nc), dtype=np.float64)
        for s in sorted(set(self.s_vals.tolist())):
            idx = np.flatnonzero(self.s_vals == s)
            m_s = int(idx.size)
            if m_s == 0:
                continue
            # counts of each h within this s
            n_sk = np.zeros(nc, dtype=np.float64)
            for j in idx:
                n_sk[int(self.h_vals[j])] += 1.0
            for j in idx:
                hj = int(self.h_vals[j])
                M[j, :] = -n_sk / m_s
                M[j, hj] += 1.0
        return M

    def loading_L(self, beta: np.ndarray) -> np.ndarray:
        C = np.asarray(beta[self.C_slice], dtype=np.float64)
        return self.M_LC @ C

    def build_design(self, th0: np.ndarray, th1: np.ndarray) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        idx = np.arange(self.S)
        X[:, idx, self.b_slice.start + idx] = 1.0
        for j in range(self.S):
            sj = int(self.s_vals[j]) - 1
            X[:, j, self.A_slice.start + sj] = th0
            # θ column block for C: th1 * M[j, :]
            for k in range(self.n_c):
                w = float(self.M_LC[j, k])
                if w != 0.0:
                    X[:, j, self.C_slice.start + k] = th1 * w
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

    def channel_curves(self, beta: np.ndarray) -> Dict[str, Any]:
        beta = np.asarray(beta, dtype=np.float64)
        A = beta[self.A_slice].copy()
        C = beta[self.C_slice].copy()
        L = self.loading_L(beta)
        rows = []
        for j, (s, h) in enumerate(self.states):
            rows.append(
                {
                    "s": int(s),
                    "h": int(h),
                    "C": float(C[int(h)]),
                    "L": float(L[j]),
                }
            )
        return {
            "s_grid": np.arange(1, self.n + 1),
            "A_s": A,
            "h_grid": np.arange(self.m + 1),
            "C_h": C,
            "L_u": L,
            "a_gaps": extract_deltas(A),
            "c_gaps": extract_deltas(C),
            "state_table": rows,
        }


def make_scrm_hw_specs(
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
) -> List[SCRM_hwSpec]:
    return [
        SCRM_hwSpec(int(m_design[i]), int(n_design[i]), state_design[i])
        for i in range(len(m_design))
    ]
