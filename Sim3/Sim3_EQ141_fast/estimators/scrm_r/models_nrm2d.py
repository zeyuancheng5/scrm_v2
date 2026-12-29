"""Unrestricted 2D-NRM with per-item zero-sum constraints."""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from estimators.scrm_r.reparam import FreeMap
from estimators.scrm_r.spec import DesignBundle, ItemModelSpec, SpecMeta, response_state_counts


class NRM2D_UnrestrictedSpec(ItemModelSpec):
    """
    eta_u = b_u + a1_u * gamma + a2_u * theta
    with sum_u b_u = sum_u a1_u = sum_u a2_u = 0.
    Optionally fix a2_0 = 0 on Item 1 to remove rotational indeterminacy.
    """

    name = "2D-NRM-unrestricted"

    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]], *, fix_a2_0: bool = False):
        meta = SpecMeta(name="2D-NRM-unrestricted", m=m, n=n, states=states)
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.fix_a2_0 = bool(fix_a2_0)

        self.n_b = self.S
        self.n_a1 = self.S
        self.n_a2 = self.S
        self.n_params = 3 * self.S
        self.b_slice = slice(0, self.S)
        self.a1_slice = slice(self.S, 2 * self.S)
        self.a2_slice = slice(2 * self.S, 3 * self.S)

        self.param_names = (
            [f"b_{s}-{h}" for s, h in self.states]
            + [f"a1_{s}-{h}" for s, h in self.states]
            + [f"a2_{s}-{h}" for s, h in self.states]
        )
        self.design_depends_on_beta = False

    def build_design(self, th0: np.ndarray, th1: np.ndarray) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        idx = np.arange(self.S)
        X[:, idx, idx] = 1.0
        X[:, idx, self.S + idx] = th0[:, None]
        X[:, idx, 2 * self.S + idx] = th1[:, None]
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def bounds(self) -> List[Tuple[float | None, float | None]]:
        return [(-15.0, 15.0)] * self.n_params

    def constraints(self) -> List[Dict[str, Any]]:
        out = []
        for sl in (self.b_slice, self.a1_slice, self.a2_slice):
            c = np.zeros(self.n_params)
            c[sl] = 1.0
            out.append({"type": "eq", "fun": lambda p, c=c: float(c @ p), "jac": lambda p, c=c: c})
        return out

    def n_free(self) -> int:
        return 3 * (self.S - 1) - (1 if (self.fix_a2_0 and self.S >= 2) else 0)

    def build_freemap(self) -> FreeMap:
        S = self.S
        b_mem = np.arange(0, S - 1, dtype=np.int64)
        a1_mem = np.arange(S, 2 * S - 1, dtype=np.int64)
        if self.fix_a2_0 and S >= 2:
            a2_mem = np.arange(2 * S + 1, 3 * S - 1, dtype=np.int64)
            fixed_idx = np.array([2 * S], dtype=np.int64)
            fixed_val = np.array([0.0], dtype=np.float64)
        else:
            a2_mem = np.arange(2 * S, 3 * S - 1, dtype=np.int64)
            fixed_idx = np.zeros(0, dtype=np.int64)
            fixed_val = np.zeros(0, dtype=np.float64)

        free_idx = np.concatenate([b_mem, a1_mem, a2_mem])
        sumzero = [
            (b_mem, S - 1),
            (a1_mem, 2 * S - 1),
            (np.arange(2 * S, 3 * S - 1, dtype=np.int64), 3 * S - 1),
        ]
        fm = FreeMap(
            n_full=self.n_params,
            free_idx=free_idx,
            fixed_idx=fixed_idx,
            fixed_val=fixed_val,
            sumzero=sumzero,
        )
        fm.bounds_free = [(-15.0, 15.0)] * int(free_idx.size)
        return fm

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        counts = response_state_counts(self.S, response)
        std = max(float(counts.std(ddof=1)), 1.0)
        b = ((counts - counts.mean()) / std) * kickoff_point
        b = b - b.mean()
        beta = np.zeros(self.n_params, dtype=np.float64)
        beta[self.b_slice] = b
        a1 = np.linspace(-0.5, 0.5, self.S)
        a1 = a1 - a1.mean()
        a2 = np.linspace(-0.2, 0.2, self.S)
        if self.fix_a2_0 and self.S >= 2:
            a2[0] = 0.0
            a2[1:] = np.linspace(-0.2, 0.2, self.S - 1)
            a2[-1] = -float(np.sum(a2[:-1]))
        else:
            a2 = a2 - a2.mean()
        beta[self.a1_slice] = a1
        beta[self.a2_slice] = a2
        return beta


def make_nrm2d_unrestricted_specs(
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
) -> List[NRM2D_UnrestrictedSpec]:
    n_items = len(m_design)
    return [
        NRM2D_UnrestrictedSpec(
            int(m_design[i]),
            int(n_design[i]),
            state_design[i],
            fix_a2_0=(i == 0),
        )
        for i in range(n_items)
    ]
