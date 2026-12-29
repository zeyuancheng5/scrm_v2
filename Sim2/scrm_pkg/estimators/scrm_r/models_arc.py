"""SCRM-rC: SCRM-r + bilinear interaction κ A_s R_r γ θ.

η_u = b_u + A_s γ + R_r θ + κ A_s R_r γ θ
Nests SCRM-r at κ ≡ 0.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from estimators.ar_em_protocol import AR_INCREMENT_INIT
from estimators.scrm_r.reparam_ar import extract_deltas, init_monotone_sumzero_channel
from estimators.scrm_r.reparam_arc import build_freemap_arc, free_bounds_arc
from estimators.scrm_r.spec import DesignBundle, ItemModelSpec, SpecMeta, response_state_counts


class SCRM_rCSpec(ItemModelSpec):
    name = "SCRM-rC"

    def __init__(
        self,
        m: int,
        n: int,
        states: Sequence[Tuple[int, int]],
        *,
        kappa_fixed: Optional[float] = None,
    ):
        meta = SpecMeta(name="SCRM-rC", m=m, n=n, states=states)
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
        self.n_r = self.M_r
        self.n_c = 1
        self.n_params = self.n_b + self.n_a + self.n_r + self.n_c
        self.b_slice = slice(0, self.n_b)
        self.A_slice = slice(self.n_b, self.n_b + self.n_a)
        self.R_slice = slice(self.n_b + self.n_a, self.n_b + self.n_a + self.n_r)
        self.c_index = self.n_params - 1
        # None → free κ; float → pin κ to that value (usually 0)
        self.kappa_fixed = None if kappa_fixed is None else float(kappa_fixed)
        self.kappa_free = self.kappa_fixed is None

        self.param_names = (
            [f"b_{s}-{h}" for s, h in self.states]
            + [f"A_s{s}" for s in range(1, self.n + 1)]
            + [f"R_r{int(rv)}" for rv in self.r_levels]
            + ["kappa"]
        )
        self.design_depends_on_beta = True

    def build_freemap(self):
        return build_freemap_arc(
            n_params=self.n_params,
            b_slice=self.b_slice,
            A_slice=self.A_slice,
            R_slice=self.R_slice,
            c_index=self.c_index,
            n_b=self.n_b,
            n_a=self.n_a,
            n_r=self.n_r,
            kappa_free=self.kappa_free,
            kappa_fixed=0.0 if self.kappa_fixed is None else self.kappa_fixed,
        )

    def free_bounds(self):
        return free_bounds_arc(self.build_freemap())

    def n_free(self) -> int:
        base = (self.S - 1) + max(self.n_a - 1, 0) + max(self.n_r - 1, 0)
        return base + int(self.kappa_free)

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        return [(None, None)] * self.n_params

    def constraints(self) -> List[Dict[str, Any]]:
        c_b = np.zeros(self.n_params)
        c_b[self.b_slice] = 1.0
        return [{"type": "eq", "fun": lambda p, c=c_b: float(c @ p), "jac": lambda p, c=c_b: c}]

    def normalize_params(self, beta: np.ndarray) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64).copy()
        if not self.kappa_free:
            beta[self.c_index] = float(self.kappa_fixed)
        return beta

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
        beta[self.c_index] = 0.0 if self.kappa_fixed is None else float(self.kappa_fixed)
        return beta

    def eta_and_jac(
        self, th0: np.ndarray, th1: np.ndarray, beta: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        beta = np.asarray(beta, dtype=np.float64).ravel()
        b = beta[self.b_slice]
        A = beta[self.A_slice]
        R = beta[self.R_slice]
        kappa = float(beta[self.c_index])
        K = int(th0.shape[0])
        S = self.S
        eta = np.zeros((K, S), dtype=np.float64)
        jac = np.zeros((K, S, self.n_params), dtype=np.float64)

        A_of = A[self.s_vals - 1]
        R_of = R[self.r_index]
        # η = b + Aγ + Rθ + κ A R γ θ
        gth = th0[:, None]  # (K,1)
        tth = th1[:, None]
        inter = kappa * A_of[None, :] * R_of[None, :] * gth * tth
        eta[:, :] = b[None, :] + gth * A_of[None, :] + tth * R_of[None, :] + inter

        idx = np.arange(S)
        jac[:, idx, self.b_slice.start + idx] = 1.0
        for j in range(S):
            sj = int(self.s_vals[j]) - 1
            rk = int(self.r_index[j])
            Aj = float(A_of[j])
            Rj = float(R_of[j])
            # ∂η/∂A_s = γ + κ R γ θ = γ (1 + κ R θ)
            jac[:, j, self.A_slice.start + sj] = th0 * (1.0 + kappa * Rj * th1)
            # ∂η/∂R_r = θ + κ A γ θ = θ (1 + κ A γ)
            jac[:, j, self.R_slice.start + rk] = th1 * (1.0 + kappa * Aj * th0)
            # ∂η/∂κ = A R γ θ
            jac[:, j, self.c_index] = Aj * Rj * th0 * th1
        return np.clip(eta, -75.0, 75.0), jac

    def build_design(
        self,
        th0: np.ndarray,
        th1: np.ndarray,
        beta: Optional[np.ndarray] = None,
    ) -> DesignBundle:
        if beta is None:
            beta = np.zeros(self.n_params, dtype=np.float64)
        eta, jac = self.eta_and_jac(th0, th1, beta)
        offset = eta - np.einsum("ksr,r->ks", jac, beta, optimize=True)
        return DesignBundle(X=jac, offset=offset)

    def channel_curves(self, beta: np.ndarray) -> Dict[str, Any]:
        beta = np.asarray(beta, dtype=np.float64)
        A = beta[self.A_slice].copy()
        R = beta[self.R_slice].copy()
        kappa = float(beta[self.c_index])
        rows = []
        for j, (s, h) in enumerate(self.states):
            sj = int(s) - 1
            rk = int(self.r_index[j])
            rows.append(
                {
                    "s": int(s),
                    "h": int(h),
                    "r": int(self.r_vals[j]),
                    "A": float(A[sj]),
                    "R": float(R[rk]),
                    "kappa": kappa,
                    "W": float(kappa * A[sj] * R[rk]),  # coeff on γθ
                    "b": float(beta[self.b_slice][j]),
                }
            )
        return {
            "s_grid": np.arange(1, self.n + 1),
            "A_s": A,
            "r_levels": self.r_levels.copy(),
            "R_r": R,
            "kappa": kappa,
            "A_increments": extract_deltas(A),
            "R_increments": extract_deltas(R),
            "state_table": rows,
        }


def make_scrm_rc_specs(
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    kappa_fixed: Optional[Sequence[Optional[float]]] = None,
) -> List[SCRM_rCSpec]:
    """kappa_fixed[i] = None → free; float → pin that item's κ."""
    out = []
    for i in range(len(m_design)):
        kf = None if kappa_fixed is None else kappa_fixed[i]
        out.append(
            SCRM_rCSpec(
                int(m_design[i]),
                int(n_design[i]),
                state_design[i],
                kappa_fixed=kf,
            )
        )
    return out
