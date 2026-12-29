"""IRTree: γ,θ jointly govern continue; θ governs IRT-style correct pick."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from estimators.ar_em_protocol import AR_INCREMENT_INIT
from estimators.scrm_r.irtree_forward import build_r_lookup, irtree_log_probs_jac_batch
from estimators.scrm_r.reparam_ar import extract_deltas, init_monotone_sumzero_channel
from estimators.scrm_r.reparam_irtree import build_freemap_irtree, free_bounds_irtree
from estimators.scrm_r.spec import DesignBundle, ItemModelSpec, SpecMeta


class IRTreeSpec(ItemModelSpec):
    """
    IRTree on (s,h):

      P(s+1 | s,h) = σ(A_s γ + W_s θ)     for 1 ≤ s < n
      P(+ | s,h)   = σ(R_r θ)             for h < m, r = 2h − s

    Terminal P(s,h) = sum of path products (forward accumulation).
  """

    name = "IRTree"

    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name="IRTree", m=m, n=n, states=states)
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.r_vals = (2 * self.h_vals - self.s_vals).astype(np.int64)
        self.r_levels = np.unique(self.r_vals)
        self.M_r = int(self.r_levels.shape[0])

        self.n_a = self.n
        self.n_w = self.n
        self.n_r = self.M_r
        self.n_params = self.n_a + self.n_w + self.n_r
        self.A_slice = slice(0, self.n_a)
        self.W_slice = slice(self.n_a, self.n_a + self.n_w)
        self.R_slice = slice(self.n_a + self.n_w, self.n_params)

        self.param_names = (
            [f"A_s{s}" for s in range(1, self.n + 1)]
            + [f"W_s{s}" for s in range(1, self.n + 1)]
            + [f"R_r{int(rv)}" for rv in self.r_levels]
        )
        self.design_depends_on_beta = True
        self.state_s = self.s_vals.copy()
        self.state_h = self.h_vals.copy()
        self.r_lookup = build_r_lookup(self.m, self.n, self.r_levels)

    def build_freemap(self):
        return build_freemap_irtree(self)

    def free_bounds(self):
        return free_bounds_irtree(self, self.build_freemap())

    def n_free(self) -> int:
        return (
            max(self.n_a - 1, 0)
            + max(self.n_w - 1, 0)
            + max(self.n_r - 1, 0)
        )

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        return [(None, None)] * self.n_params

    def constraints(self) -> List[Dict[str, Any]]:
        return []

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        del response, kickoff_point
        beta = np.zeros(self.n_params, dtype=np.float64)
        inc = AR_INCREMENT_INIT
        if self.n_a >= 2:
            beta[self.A_slice] = init_monotone_sumzero_channel(self.n_a, inc)
        if self.n_w >= 2:
            beta[self.W_slice] = init_monotone_sumzero_channel(self.n_w, inc)
        if self.n_r >= 2:
            beta[self.R_slice] = init_monotone_sumzero_channel(self.n_r, inc)
        return beta

    def _split_beta(self, beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        beta = np.asarray(beta, dtype=np.float64).ravel()
        return beta[self.A_slice], beta[self.W_slice], beta[self.R_slice]

    def eta_and_jac(
        self, th0: np.ndarray, th1: np.ndarray, beta: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        A, W, R = self._split_beta(beta)
        logp, jac = irtree_log_probs_jac_batch(
            self.m,
            self.n,
            A,
            W,
            R,
            self.r_levels,
            self.r_lookup,
            self.state_s,
            self.state_h,
            th0,
            th1,
        )
        eta = logp - logp.max(axis=1, keepdims=True)
        return np.clip(eta, -75.0, 75.0), jac

    def build_design(
        self,
        th0: np.ndarray,
        th1: np.ndarray,
        beta: Optional[np.ndarray] = None,
    ) -> DesignBundle:
        if beta is None:
            beta = self.init_param(np.zeros(0, dtype=np.int64))
        eta, jac = self.eta_and_jac(th0, th1, beta)
        offset = eta - np.einsum("ksr,r->ks", jac, beta, optimize=True)
        return DesignBundle(X=jac, offset=offset)

    def channel_curves(self, beta: np.ndarray) -> Dict[str, np.ndarray]:
        beta = np.asarray(beta, dtype=np.float64)
        return {
            "s_grid": np.arange(1, self.n + 1),
            "A_s": beta[self.A_slice].copy(),
            "W_s": beta[self.W_slice].copy(),
            "A_increments": extract_deltas(beta[self.A_slice]),
            "W_increments": extract_deltas(beta[self.W_slice]),
            "r_levels": self.r_levels.copy(),
            "R_r": beta[self.R_slice].copy(),
            "R_increments": extract_deltas(beta[self.R_slice]),
        }


def make_irtree_specs(
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
) -> List[IRTreeSpec]:
    return [
        IRTreeSpec(int(m_design[i]), int(n_design[i]), state_design[i])
        for i in range(len(m_design))
    ]


def init_irtree_from_scrm_r(tree_spec: IRTreeSpec, ar_spec, ar_beta: np.ndarray) -> np.ndarray:
    ar_beta = np.asarray(ar_beta, dtype=np.float64)
    beta = tree_spec.init_param(np.zeros(0, dtype=np.int64))
    beta[tree_spec.A_slice] = ar_beta[ar_spec.A_slice]
    beta[tree_spec.R_slice] = ar_beta[ar_spec.R_slice]
    beta[tree_spec.W_slice] = init_monotone_sumzero_channel(
        tree_spec.n_w, AR_INCREMENT_INIT * 0.5
    )
    return beta
