"""SCRM-rm: η = b_u + A_s γ + (ρ_r * e_s) θ.

Multiplicative s-scale on the shared monotone ρ_r ladder.
Identification: e_{s_min} ≡ 1; other e_s ≥ 0.
Nests SCRM-r at e ≡ 1.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from estimators.ar_em_protocol import AR_INCREMENT_INIT
from estimators.scrm_r.reparam_ar import extract_deltas, init_monotone_sumzero_channel
from estimators.scrm_r.reparam_srm import build_freemap_rho_e_s, free_bounds_srm
from estimators.scrm_r.spec import DesignBundle, ItemModelSpec, SpecMeta, response_state_counts


class SCRM_rmSpec(ItemModelSpec):
    name = "SCRM-rm"

    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name="SCRM-rm", m=m, n=n, states=states)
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

        self.s_levels = np.array(sorted(set(self.s_vals.tolist())), dtype=np.int64)
        self.s_index = np.searchsorted(self.s_levels, self.s_vals).astype(np.int64)
        # e_{s_min} = 1
        self.s_min = int(self.s_levels.min())
        self.e_free_mask = self.s_levels != self.s_min
        self.anchor_s = [self.s_min]
        self.free_s = [int(s) for s in self.s_levels[self.e_free_mask].tolist()]

        self.n_b = self.S
        self.n_a = self.n
        self.n_rho = self.M_r
        self.n_e = int(self.s_levels.size)
        self.n_r = self.M_r
        self.n_params = self.n_b + self.n_a + self.n_rho + self.n_e
        self.b_slice = slice(0, self.n_b)
        self.A_slice = slice(self.n_b, self.n_b + self.n_a)
        self.rho_slice = slice(self.n_b + self.n_a, self.n_b + self.n_a + self.n_rho)
        self.e_slice = slice(self.n_b + self.n_a + self.n_rho, self.n_params)
        self.R_slice = self.rho_slice

        self.param_names = (
            [f"b_{s}-{h}" for s, h in self.states]
            + [f"A_s{s}" for s in range(1, self.n + 1)]
            + [f"rho_r{int(rv)}" for rv in self.r_levels]
            + [f"e_s{int(s)}" for s in self.s_levels]
        )
        self.design_depends_on_beta = True

    def build_freemap(self):
        return build_freemap_rho_e_s(
            n_params=self.n_params,
            b_slice=self.b_slice,
            A_slice=self.A_slice,
            rho_slice=self.rho_slice,
            e_slice=self.e_slice,
            n_a=self.n_a,
            s_levels=self.s_levels,
            free_mask=self.e_free_mask,
            n_rho=self.n_rho,
        )

    def free_bounds(self):
        return free_bounds_srm(self.build_freemap())

    def n_free(self) -> int:
        return (
            (self.S - 1)
            + max(self.n_a - 1, 0)
            + max(self.n_rho - 1, 0)
            + int(self.e_free_mask.sum())
        )

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        b: List[Tuple[Optional[float], Optional[float]]] = [(None, None)] * self.n_params
        for i, free in enumerate(self.e_free_mask):
            if free:
                b[self.e_slice.start + i] = (0.0, None)
            else:
                b[self.e_slice.start + i] = (1.0, 1.0)
        return b

    def constraints(self) -> List[Dict[str, Any]]:
        c_b = np.zeros(self.n_params)
        c_b[self.b_slice] = 1.0
        return [{"type": "eq", "fun": lambda p, c=c_b: float(c @ p), "jac": lambda p, c=c_b: c}]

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
        beta[self.e_slice] = 1.0
        return beta

    def loading_L(self, beta: np.ndarray) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64)
        return beta[self.rho_slice][self.r_index] * beta[self.e_slice][self.s_index]

    def eta_and_jac(
        self, th0: np.ndarray, th1: np.ndarray, beta: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        beta = np.asarray(beta, dtype=np.float64).ravel()
        b = beta[self.b_slice]
        A = beta[self.A_slice]
        rho = beta[self.rho_slice]
        e = beta[self.e_slice]
        K = int(th0.shape[0])
        S = self.S
        R = self.n_params
        eta = np.zeros((K, S), dtype=np.float64)
        jac = np.zeros((K, S, R), dtype=np.float64)

        e_of = e[self.s_index]
        rho_of = rho[self.r_index]
        L = rho_of * e_of
        A_of = A[self.s_vals - 1]

        eta[:, :] = b[None, :] + th0[:, None] * A_of[None, :] + th1[:, None] * L[None, :]

        idx = np.arange(S)
        jac[:, idx, self.b_slice.start + idx] = 1.0
        for j in range(S):
            sj = int(self.s_vals[j]) - 1
            rk = int(self.r_index[j])
            ek = int(self.s_index[j])
            jac[:, j, self.A_slice.start + sj] = th0
            jac[:, j, self.rho_slice.start + rk] = th1 * e_of[j]
            jac[:, j, self.e_slice.start + ek] = th1 * rho_of[j]
        return np.clip(eta, -75.0, 75.0), jac

    def build_design(
        self,
        th0: np.ndarray,
        th1: np.ndarray,
        beta: Optional[np.ndarray] = None,
    ) -> DesignBundle:
        if beta is None:
            beta = np.zeros(self.n_params, dtype=np.float64)
            beta[self.e_slice] = 1.0
        eta, jac = self.eta_and_jac(th0, th1, beta)
        offset = eta - np.einsum("ksr,r->ks", jac, beta, optimize=True)
        return DesignBundle(X=jac, offset=offset)

    def channel_curves(self, beta: np.ndarray) -> Dict[str, Any]:
        beta = np.asarray(beta, dtype=np.float64)
        A = beta[self.A_slice].copy()
        rho = beta[self.rho_slice].copy()
        e_s = beta[self.e_slice].copy()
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
                    "e_s": float(e_s[self.s_index[j]]),
                    "e_free": bool(self.e_free_mask[self.s_index[j]]),
                }
            )
        return {
            "s_grid": np.arange(1, self.n + 1),
            "A_s": A,
            "A_increments": extract_deltas(A),
            "r_levels": self.r_levels.copy(),
            "rho_r": rho,
            "s_levels": self.s_levels.copy(),
            "e_s": e_s,
            "anchor_s": list(self.anchor_s),
            "free_s": list(self.free_s),
            "L_u": L,
            "state_table": rows,
        }


def make_l2srm_specs(
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
) -> List[SCRM_rmSpec]:
    return [
        SCRM_rmSpec(int(m_design[i]), int(n_design[i]), state_design[i])
        for i in range(len(m_design))
    ]
