"""SCRM-r: direct monotone sum-zero A_s, R_r + sum-zero b."""
from __future__ import annotations

from numbers import Integral
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from estimators.ar_em_protocol import AR_INCREMENT_INIT
from estimators.scrm_r.reparam_ar import build_freemap_ar, extract_deltas, init_monotone_sumzero_channel
from estimators.scrm_r.spec import DesignBundle, ItemModelSpec, SpecMeta, response_state_counts


class SCRM_rSpec(ItemModelSpec):
    """
    η_u = b_u + A_s γ + R_r θ  with r = 2h − s.

    Per item:
      - b_u: Σ_u b_u = 0
      - A_s for s=1..n: monotone non-decreasing, Σ_s A_s = 0
      - R_r for each r level: monotone in r, Σ_r R_r = 0
    """

    name = "SCRM-r"

    def __init__(
        self,
        m: int,
        n: int,
        states: Sequence[Tuple[int, int]],
        *,
        r_soft_lambda: float = 0.0,
        r_soft_scale_by_P: bool = True,
        relax_s_monotonicity: bool = False,
        relax_r_monotonicity: bool = False,
    ):
        meta = SpecMeta(name="SCRM-r", m=m, n=n, states=states)
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.r_vals = (2 * self.h_vals - self.s_vals).astype(np.int64)
        self.r_levels = np.unique(self.r_vals)
        self.M_r = int(self.r_levels.shape[0])

        self.n_b = self.S
        self.n_a = self.n
        self.n_r = self.M_r
        self.n_params = self.n_b + self.n_a + self.n_r
        self.b_slice = slice(0, self.n_b)
        self.A_slice = slice(self.n_b, self.n_b + self.n_a)
        self.R_slice = slice(self.n_b + self.n_a, self.n_params)

        self.param_names = (
            [f"b_{s}-{h}" for s, h in self.states]
            + [f"A_s{s}" for s in range(1, self.n + 1)]
            + [f"R_r{int(rv)}" for rv in self.r_levels]
        )
        self.design_depends_on_beta = False
        self.r_index = np.searchsorted(self.r_levels, self.r_vals).astype(np.int64)
        self.r_soft_lambda = float(r_soft_lambda)
        self.r_soft_scale_by_P = bool(r_soft_scale_by_P)
        self.s_unrestricted_increment_indices = (
            tuple(range(max(self.n_a - 1, 0))) if relax_s_monotonicity else ()
        )
        self.r_unrestricted_increment_indices = (
            tuple(range(max(self.n_r - 1, 0))) if relax_r_monotonicity else ()
        )

    def build_design(self, th0: np.ndarray, th1: np.ndarray) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        idx = np.arange(self.S)
        X[:, idx, self.b_slice.start + idx] = 1.0
        for j in range(self.S):
            sj = int(self.s_vals[j]) - 1
            rk = int(self.r_index[j])
            X[:, j, self.A_slice.start + sj] = th0
            X[:, j, self.R_slice.start + rk] = th1
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        return [(None, None)] * self.n_params

    def constraints(self) -> List[Dict[str, Any]]:
        c_b = np.zeros(self.n_params)
        c_b[self.b_slice] = 1.0
        return [{"type": "eq", "fun": lambda p, c=c_b: float(c @ p), "jac": lambda p, c=c_b: c}]

    def n_free(self) -> int:
        return (self.S - 1) + max(self.n_a - 1, 0) + max(self.n_r - 1, 0)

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
        if self.n_r >= 2:
            beta[self.R_slice] = init_monotone_sumzero_channel(self.n_r, AR_INCREMENT_INIT)
        return beta

    def channel_curves(self, beta: np.ndarray) -> Dict[str, np.ndarray]:
        A = np.asarray(beta[self.A_slice], dtype=np.float64)
        R = np.asarray(beta[self.R_slice], dtype=np.float64)
        return {
            "s_grid": np.arange(1, self.n + 1),
            "A_s": A.copy(),
            "r_levels": self.r_levels.copy(),
            "R_r": R.copy(),
            "A_increments": extract_deltas(A),
            "R_increments": extract_deltas(R),
            "A_increments_signed": np.diff(A) if A.size > 1 else np.zeros(0, dtype=np.float64),
            "R_increments_signed": np.diff(R) if R.size > 1 else np.zeros(0, dtype=np.float64),
            "n_A_increment_negative": int(np.sum(np.diff(A) < 0)) if A.size > 1 else 0,
            "n_R_increment_negative": int(np.sum(np.diff(R) < 0)) if R.size > 1 else 0,
            # legacy keys (same values as monotone increments, not old a/ρ gaps)
            "a_gaps": extract_deltas(A),
            "rho_gaps": extract_deltas(R),
        }


def make_scrm_r_specs(
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    *,
    r_soft_lambda: float = 0.0,
    r_soft_scale_by_P: bool = True,
    relax_s_items: Sequence[int] | None = None,
    relax_r_items: Sequence[int] | None = None,
) -> List[SCRM_rSpec]:
    n_items = len(m_design)
    if len(n_design) != n_items or len(state_design) != n_items:
        raise ValueError("m_design, n_design, and state_design must have equal lengths")

    def normalize_items(items: Sequence[int] | None, name: str) -> set[int]:
        if items is None:
            return set()
        if isinstance(items, (str, bytes)):
            raise ValueError(f"{name} must be a sequence of 1-based integer item numbers")
        normalized = []
        for item in items:
            if isinstance(item, bool) or not isinstance(item, Integral):
                raise ValueError(f"{name} must contain only 1-based integer item numbers")
            normalized.append(int(item))
        if len(set(normalized)) != len(normalized):
            raise ValueError(f"{name} contains duplicate item numbers")
        invalid = [item for item in normalized if item < 1 or item > n_items]
        if invalid:
            raise ValueError(f"{name} must contain 1-based item numbers in 1..{n_items}: {invalid}")
        return set(normalized)

    relaxed_s = normalize_items(relax_s_items, "relax_s_items")
    relaxed_r = normalize_items(relax_r_items, "relax_r_items")
    return [
        SCRM_rSpec(
            int(m_design[i]),
            int(n_design[i]),
            state_design[i],
            r_soft_lambda=r_soft_lambda,
            r_soft_scale_by_P=r_soft_scale_by_P,
            relax_s_monotonicity=(i + 1) in relaxed_s,
            relax_r_monotonicity=(i + 1) in relaxed_r,
        )
        for i in range(n_items)
    ]


def channel_AR_ar(spec: SCRM_rSpec, beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    beta = np.asarray(beta, dtype=np.float64)
    Alev = beta[spec.A_slice]
    Rlev = beta[spec.R_slice]
    A = Alev[spec.s_vals - 1]
    R = Rlev[spec.r_index]
    return A, R
