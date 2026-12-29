"""SCRM-r item model: η_u = b_u + A_s γ + R_r θ, r = 2h − s."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from estimators.scrm_r.spec import DesignBundle, ItemModelSpec, SpecMeta, response_state_counts


class SCRM_rSpec(ItemModelSpec):
    """
    Additive SCRM-r on states u=(s,h):

        η_u = b_u + A_s γ + R_r θ,   r = 2h − s

    with cumulative loadings
        A_s = Σ_{j=0}^{s-1} a_j  (a_0 ≡ 0),
        R_r = Σ_{ℓ ≤ r} ρ_ℓ     (ρ at r_min ≡ 0),
    and identification Σ_u b_u = 0.
    Softmax is over (s,h) states (not over r).
    """

    def __init__(
        self,
        m: int,
        n: int,
        states: Sequence[Tuple[int, int]],
        *,
        rho_nonneg: bool = False,
        a_nonneg: bool = False,
    ):
        meta = SpecMeta(name="SCRM-r", m=m, n=n, states=states)
        self.name = meta.name
        self.m = m
        self.n = n
        self.rho_nonneg = bool(rho_nonneg)
        self.a_nonneg = bool(a_nonneg)
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.r_vals = (2 * self.h_vals - self.s_vals).astype(np.int64)
        self.r_levels = np.unique(self.r_vals)
        self.M_r = int(self.r_levels.shape[0])
        self.r_index = np.searchsorted(self.r_levels, self.r_vals).astype(np.int64)

        self.n_b, self.n_a, self.n_rho = self.S, n, self.M_r
        self.n_params = self.n_b + self.n_a + self.n_rho
        self.b_slice = slice(0, self.n_b)
        self.a_slice = slice(self.n_b, self.n_b + self.n_a)
        self.rho_slice = slice(self.n_b + self.n_a, self.n_params)
        self.param_names = (
            [f"b_{s}-{h}" for s, h in self.states]
            + [f"a{r}" for r in range(n)]
            + [f"rho_r{int(rv)}" for rv in self.r_levels]
        )
        self.design_depends_on_beta = False

        self.a_mask = np.zeros((self.S, n), dtype=np.float64)
        for j in range(self.S):
            s = int(self.s_vals[j])
            if s > 0:
                self.a_mask[j, :s] = 1.0

        self.rho_mask = np.zeros((self.S, self.M_r), dtype=np.float64)
        for j in range(self.S):
            k = int(self.r_index[j])
            self.rho_mask[j, : k + 1] = 1.0

    def build_design(self, th0: np.ndarray, th1: np.ndarray) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        idx = np.arange(self.S)
        X[:, idx, self.b_slice.start + idx] = 1.0
        X[:, :, self.a_slice] = th0[:, None, None] * self.a_mask[None, :, :]
        X[:, :, self.rho_slice] = th1[:, None, None] * self.rho_mask[None, :, :]
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        b: List[Tuple[Optional[float], Optional[float]]] = [(None, None)] * self.n_params
        b[self.a_slice.start] = (0.0, 0.0)  # a0
        b[self.rho_slice.start] = (0.0, 0.0)  # rho at min r
        if self.a_nonneg:
            for i in range(self.a_slice.start + 1, self.a_slice.stop):
                b[i] = (0.0, None)
        if self.rho_nonneg:
            # Monotone R_r via L-BFGS-B box bounds on free ρ (θ polarity fixed).
            for i in range(self.rho_slice.start + 1, self.rho_slice.stop):
                b[i] = (0.0, None)
        return b

    def constraints(self) -> List[Dict[str, Any]]:
        c_b = np.zeros(self.n_params)
        c_b[self.b_slice] = 1.0
        return [{"type": "eq", "fun": lambda p, c=c_b: float(c @ p), "jac": lambda p, c=c_b: c}]

    def n_free(self) -> int:
        return (self.S - 1) + (self.n - 1) + (self.M_r - 1)

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        counts = response_state_counts(self.S, response)
        std = max(float(counts.std(ddof=1)), 1.0)
        b = ((counts - counts.mean()) / std) * kickoff_point
        b = b - b.mean()
        beta = np.zeros(self.n_params, dtype=np.float64)
        beta[self.b_slice] = b
        return beta

    def init_param_random(
        self,
        response: np.ndarray,
        rng: np.random.Generator,
        *,
        kickoff_point: float = 0.01,
        a_lo: float = 0.2,
        a_hi: float = 1.5,
        rho_lo: float = 0.2,
        rho_hi: float = 1.5,
    ) -> np.ndarray:
        """
        Random feasible start: frequency-based b + random channel gaps.
        Respects a0=ρ_min=0 and rho_nonneg bounds when set on this spec.
        """
        beta = self.init_param(response, kickoff_point=kickoff_point)
        # free a: allow sign flip unless we want positive-only (keep signed for γ freedom)
        if self.n > 1:
            a = rng.uniform(a_lo, a_hi, size=self.n - 1)
            if not self.a_nonneg and rng.random() < 0.5:
                a = -a
            beta[self.a_slice.start + 1 : self.a_slice.stop] = a
        if self.M_r > 1:
            rho = rng.uniform(rho_lo, rho_hi, size=self.M_r - 1)
            if not self.rho_nonneg and rng.random() < 0.5:
                rho = -rho
            beta[self.rho_slice.start + 1 : self.rho_slice.stop] = rho
        return beta

    def channel_curves(self, beta: np.ndarray) -> Dict[str, np.ndarray]:
        a = beta[self.a_slice]
        rho = beta[self.rho_slice]
        A_by_s = np.zeros(self.n + 1, dtype=np.float64)
        A_by_s[1:] = np.cumsum(a)
        return {
            "s_grid": np.arange(1, self.n + 1),
            "A_s": A_by_s[1:],
            "r_levels": self.r_levels.copy(),
            "R_r": np.cumsum(rho),
            "a_gaps": a.copy(),
            "rho_gaps": rho.copy(),
        }


def make_scrm_r_specs(
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    *,
    rho_nonneg: bool = False,
    a_nonneg: bool = False,
) -> List[SCRM_rSpec]:
    return [
        SCRM_rSpec(
            int(m_design[i]),
            int(n_design[i]),
            state_design[i],
            rho_nonneg=rho_nonneg,
            a_nonneg=a_nonneg,
        )
        for i in range(len(m_design))
    ]
