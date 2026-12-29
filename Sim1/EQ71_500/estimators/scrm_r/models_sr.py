"""SCRM-rSr: η = b_u + A_s γ + (ρ_r + ε_{s,r}) θ, r = 2h − s.

Nests SCRM-r at ε≡0. Shared ρ_r is monotone sum-zero; ε is within-s sum-zero.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from estimators.ar_em_protocol import AR_INCREMENT_INIT
from estimators.scrm_r.reparam_ar import extract_deltas, init_monotone_sumzero_channel
from estimators.scrm_r.reparam_within import (
    build_freemap_rho_eps,
    build_within_groups,
    free_bounds_within,
)
from estimators.scrm_r.spec import DesignBundle, ItemModelSpec, SpecMeta, response_state_counts


class SCRM_rSrSpec(ItemModelSpec):
    name = "SCRM-rSr"

    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name="SCRM-rSr", m=m, n=n, states=states)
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

        self.n_b = self.S
        self.n_a = self.n
        self.n_rho = self.M_r
        self.n_eps = self.S
        self.n_r = self.M_r  # alias
        self.n_params = self.n_b + self.n_a + self.n_rho + self.n_eps
        self.b_slice = slice(0, self.n_b)
        self.A_slice = slice(self.n_b, self.n_b + self.n_a)
        self.rho_slice = slice(self.n_b + self.n_a, self.n_b + self.n_a + self.n_rho)
        self.eps_slice = slice(self.n_b + self.n_a + self.n_rho, self.n_params)
        self.R_slice = self.rho_slice  # SCRM_r-compatible alias

        self.groups = build_within_groups(self.s_vals, self.r_vals)
        self.param_names = (
            [f"b_{s}-{h}" for s, h in self.states]
            + [f"A_s{s}" for s in range(1, self.n + 1)]
            + [f"rho_r{int(rv)}" for rv in self.r_levels]
            + [f"eps_{s}-{h}_r{int(2 * h - s)}" for s, h in self.states]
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
            X[:, j, self.A_slice.start + sj] = th0
            X[:, j, self.rho_slice.start + rk] = th1
            X[:, j, self.eps_slice.start + j] = th1
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        return [(None, None)] * self.n_params

    def constraints(self) -> List[Dict[str, Any]]:
        c_b = np.zeros(self.n_params)
        c_b[self.b_slice] = 1.0
        return [{"type": "eq", "fun": lambda p, c=c_b: float(c @ p), "jac": lambda p, c=c_b: c}]

    def n_free(self) -> int:
        n = (self.S - 1) + max(self.n_a - 1, 0) + max(self.n_rho - 1, 0)
        for g in self.groups:
            n += max(int(g.state_idx.size) - 1, 0)
        return n

    def build_freemap(self):
        return build_freemap_rho_eps(
            n_params=self.n_params,
            b_slice=self.b_slice,
            A_slice=self.A_slice,
            rho_slice=self.rho_slice,
            eps_slice=self.eps_slice,
            n_a=self.n_a,
            key_levels=self.r_levels,
            key_index=self.r_index,
            groups=self.groups,
        )

    def free_bounds(self):
        return free_bounds_within(self.build_freemap())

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
        # ε starts at 0 → equivalent to SCRM_r cold start on ρ
        return beta

    def loading_L(self, beta: np.ndarray) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64)
        return beta[self.rho_slice][self.r_index] + beta[self.eps_slice]

    def channel_curves(self, beta: np.ndarray) -> Dict[str, Any]:
        beta = np.asarray(beta, dtype=np.float64)
        A = beta[self.A_slice].copy()
        rho = beta[self.rho_slice].copy()
        eps = beta[self.eps_slice].copy()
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
                    "eps": float(eps[j]),
                }
            )
        return {
            "s_grid": np.arange(1, self.n + 1),
            "A_s": A,
            "A_increments": extract_deltas(A),
            "r_levels": self.r_levels.copy(),
            "rho_r": rho,
            "R_r": rho,  # alias
            "L_u": L,
            "eps_u": eps,
            "state_table": rows,
            "groups": [
                {
                    "s": g.s,
                    "r": g.keys.tolist(),
                    "L": L[g.state_idx].tolist(),
                    "eps": eps[g.state_idx].tolist(),
                    "rho": rho[np.searchsorted(self.r_levels, g.keys)].tolist(),
                }
                for g in self.groups
            ],
        }


def make_l2sr_specs(
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
) -> List[SCRM_rSrSpec]:
    return [
        SCRM_rSrSpec(int(m_design[i]), int(n_design[i]), state_design[i])
        for i in range(len(m_design))
    ]
