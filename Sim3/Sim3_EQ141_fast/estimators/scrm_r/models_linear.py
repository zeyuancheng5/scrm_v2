"""SCRM-Linear: linear-score (s, r) channel model with sum-zero intercepts."""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from estimators.scrm_r.reparam import FreeMap
from estimators.scrm_r.spec import DesignBundle, ItemModelSpec, SpecMeta, response_state_counts


class SCRM_LinearSpec(ItemModelSpec):
    """
    eta_u = b_u + alpha_s * (s_u - mean_s) * gamma + alpha_r * (r_u - mean_r) * theta
    with r = 2h - s, sum_u b_u = 0, alpha_s >= 0, alpha_r >= 0.
    """

    name = "SCRM-Linear"

    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name="SCRM-Linear", m=m, n=n, states=states)
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals.astype(np.float64)
        self.h_vals = meta.h_vals.astype(np.float64)
        self.r_vals = (2.0 * self.h_vals - self.s_vals).astype(np.float64)

        self.s_centered = self.s_vals - float(np.mean(self.s_vals))
        self.r_centered = self.r_vals - float(np.mean(self.r_vals))

        self.n_b = self.S
        self.n_params = self.n_b + 2
        self.b_slice = slice(0, self.n_b)
        self.alpha_s_idx = self.n_b
        self.alpha_r_idx = self.n_b + 1

        self.param_names = (
            [f"b_{s}-{h}" for s, h in self.states]
            + ["alpha_s", "alpha_r"]
        )
        self.design_depends_on_beta = False

    def build_design(self, th0: np.ndarray, th1: np.ndarray) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        idx = np.arange(self.S)
        X[:, idx, idx] = 1.0
        for j in range(self.S):
            X[:, j, self.alpha_s_idx] = self.s_centered[j] * th0
            X[:, j, self.alpha_r_idx] = self.r_centered[j] * th1
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def bounds(self) -> List[Tuple[float | None, float | None]]:
        return [(None, None)] * self.n_b + [(0.0, None), (0.0, None)]

    def constraints(self) -> List[Dict[str, Any]]:
        c_b = np.zeros(self.n_params)
        c_b[self.b_slice] = 1.0
        return [{"type": "eq", "fun": lambda p, c=c_b: float(c @ p), "jac": lambda p, c=c_b: c}]

    def n_free(self) -> int:
        return (self.S - 1) + 2

    def build_freemap(self) -> FreeMap:
        b_members = np.arange(self.S - 1, dtype=np.int64)
        drop_b = self.S - 1
        free_idx = np.concatenate([b_members, np.array([self.alpha_s_idx, self.alpha_r_idx], dtype=np.int64)])
        fm = FreeMap(
            n_full=self.n_params,
            free_idx=free_idx,
            fixed_idx=np.zeros(0, dtype=np.int64),
            fixed_val=np.zeros(0, dtype=np.float64),
            sumzero=[(b_members, drop_b)],
        )
        fm.bounds_free = [(None, None)] * (self.S - 1) + [(0.0, None), (0.0, None)]
        return fm

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        counts = response_state_counts(self.S, response)
        std = max(float(counts.std(ddof=1)), 1.0)
        b = ((counts - counts.mean()) / std) * kickoff_point
        b = b - b.mean()
        beta = np.zeros(self.n_params, dtype=np.float64)
        beta[self.b_slice] = b
        beta[self.alpha_s_idx] = 0.5
        beta[self.alpha_r_idx] = 0.5
        return beta


def make_scrm_linear_specs(
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
) -> List[SCRM_LinearSpec]:
    n_items = len(m_design)
    if len(n_design) != n_items or len(state_design) != n_items:
        raise ValueError("m_design, n_design, and state_design must have equal lengths")
    return [
        SCRM_LinearSpec(int(m_design[i]), int(n_design[i]), state_design[i])
        for i in range(n_items)
    ]
