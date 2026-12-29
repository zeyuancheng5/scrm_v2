"""SCRM-rs: η = b_u + A_s γ + (ρ_r + ε_s) θ.

ε depends only on s. For each r, ε_{s_min(r)} ≡ 0 (anchor); other s free.
Nests SCRM-r at ε≡0. Far fewer free params than full SCRM-rSr (ε_{s,r}).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from estimators.ar_em_protocol import AR_INCREMENT_INIT
from estimators.scrm_r.reparam_ar import extract_deltas, init_monotone_sumzero_channel
from estimators.scrm_r.reparam_eps_s import (
    anchor_s_by_r,
    build_freemap_rho_eps_s,
    free_bounds_eps_s,
)
from estimators.scrm_r.spec import DesignBundle, ItemModelSpec, SpecMeta, response_state_counts


class SCRM_rsSpec(ItemModelSpec):
    name = "SCRM-rs"

    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name="SCRM-rs", m=m, n=n, states=states)
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.r_vals = (2 * self.h_vals - self.s_vals).astype(np.int64)
        self.r_levels = np.unique(self.r_vals)
        self.M_r = int(self.r_levels.shape[0])
        self.r_index = np.searchsorted(self.r_levels, self.r_vals).astype(np.int64)

        self.s_levels, self.eps_free_mask = anchor_s_by_r(self.s_vals, self.r_vals)
        self.s_index = np.searchsorted(self.s_levels, self.s_vals).astype(np.int64)
        self.anchor_s = [
            int(s) for s, free in zip(self.s_levels.tolist(), self.eps_free_mask.tolist()) if not free
        ]
        self.free_s = [
            int(s) for s, free in zip(self.s_levels.tolist(), self.eps_free_mask.tolist()) if free
        ]

        self.n_b = self.S
        self.n_a = self.n
        self.n_rho = self.M_r
        self.n_eps = int(self.s_levels.size)
        self.n_r = self.M_r
        self.n_params = self.n_b + self.n_a + self.n_rho + self.n_eps
        self.b_slice = slice(0, self.n_b)
        self.A_slice = slice(self.n_b, self.n_b + self.n_a)
        self.rho_slice = slice(self.n_b + self.n_a, self.n_b + self.n_a + self.n_rho)
        self.eps_slice = slice(self.n_b + self.n_a + self.n_rho, self.n_params)
        self.R_slice = self.rho_slice

        self.param_names = (
            [f"b_{s}-{h}" for s, h in self.states]
            + [f"A_s{s}" for s in range(1, self.n + 1)]
            + [f"rho_r{int(rv)}" for rv in self.r_levels]
            + [f"eps_s{int(s)}" for s in self.s_levels]
        )
        self.design_depends_on_beta = False

    def build_design(self, th0: np.ndarray, th1: np.ndarray) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        idx = np.arange(self.S)
        X[:, idx, self.b_slice.start + idx] = 1.0
        for j in range(self.S):
            sj = int(self.s_vals[j]) - 1
            rk = int(self.r_index[j])
            ek = int(self.s_index[j])
            X[:, j, self.A_slice.start + sj] = th0
            X[:, j, self.rho_slice.start + rk] = th1
            X[:, j, self.eps_slice.start + ek] = th1
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        return [(None, None)] * self.n_params

    def constraints(self) -> List[Dict[str, Any]]:
        c_b = np.zeros(self.n_params)
        c_b[self.b_slice] = 1.0
        return [{"type": "eq", "fun": lambda p, c=c_b: float(c @ p), "jac": lambda p, c=c_b: c}]

    def n_free(self) -> int:
        return (
            (self.S - 1)
            + max(self.n_a - 1, 0)
            + max(self.n_rho - 1, 0)
            + int(self.eps_free_mask.sum())
        )

    def build_freemap(self):
        return build_freemap_rho_eps_s(
            n_params=self.n_params,
            b_slice=self.b_slice,
            A_slice=self.A_slice,
            rho_slice=self.rho_slice,
            eps_slice=self.eps_slice,
            n_a=self.n_a,
            s_levels=self.s_levels,
            s_index=self.s_index,
            free_mask=self.eps_free_mask,
            n_rho=self.n_rho,
        )

    def free_bounds(self):
        return free_bounds_eps_s(self.build_freemap())

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        counts = response_state_counts(self.S, response)
        std = max(float(counts.std(ddof=1)), 1.0)
        b = ((counts - counts.mean()) / std) * kickoff_point
        b = b - b.mean()
        beta = np.zeros(self.n_params, dtype=np.float64)
        beta[self.b_slice] = b
        if self.n_a >= 2:
            beta[self.A_slice] = init_monotone_sumzero_channel(self.n_a, AR_INCREMENT_INIT)
        if self.n_rho >= 2:
            beta[self.rho_slice] = init_monotone_sumzero_channel(self.n_rho, AR_INCREMENT_INIT)
        return beta

    def loading_L(self, beta: np.ndarray) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64)
        return beta[self.rho_slice][self.r_index] + beta[self.eps_slice][self.s_index]

    def channel_curves(self, beta: np.ndarray) -> Dict[str, Any]:
        beta = np.asarray(beta, dtype=np.float64)
        A = beta[self.A_slice].copy()
        rho = beta[self.rho_slice].copy()
        eps_s = beta[self.eps_slice].copy()
        L = self.loading_L(beta)
        rows = []
        for j, (s, h) in enumerate(self.states):
            rows.append(
                {
                    "s": int(s),
                    "h": int(h),
                    "r": int(self.r_vals[j]),
                    "L": float(L[j]),
                    "rho": float(rho[self.r_index[j]]),
                    "eps_s": float(eps_s[self.s_index[j]]),
                    "eps_free": bool(self.eps_free_mask[self.s_index[j]]),
                }
            )
        return {
            "s_grid": np.arange(1, self.n + 1),
            "A_s": A,
            "A_increments": extract_deltas(A),
            "r_levels": self.r_levels.copy(),
            "rho_r": rho,
            "s_levels": self.s_levels.copy(),
            "eps_s": eps_s,
            "anchor_s": list(self.anchor_s),
            "free_s": list(self.free_s),
            "L_u": L,
            "state_table": rows,
        }


def make_l2srs_specs(
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
) -> List[SCRM_rsSpec]:
    return [
        SCRM_rsSpec(int(m_design[i]), int(n_design[i]), state_design[i])
        for i in range(len(m_design))
    ]
