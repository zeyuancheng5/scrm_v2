"""Free parameters for SCRM-rTree: monotone sum-zero A_s and R_r only."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from estimators.scrm_r.reparam_ar import (
    embed_monotone_sumzero,
    extract_deltas,
    jacobian_monotone_sumzero,
)
from estimators.scrm_r.spec import ItemModelSpec


@dataclass
class TreeFreeMap:
    """u = [u_A, u_R] → full β = [A_s, R_r] with monotone sum-zero channels."""

    n_full: int
    A_slice: slice
    R_slice: slice
    n_a: int
    n_r: int
    Ja: np.ndarray
    Jr: np.ndarray

    @property
    def n_free(self) -> int:
        return max(self.n_a - 1, 0) + max(self.n_r - 1, 0)

    @property
    def free_idx(self) -> np.ndarray:
        return np.arange(self.n_free, dtype=np.int64)

    def embed(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64).ravel()
        na = max(self.n_a - 1, 0)
        nr = max(self.n_r - 1, 0)
        u_A, u_R = u[:na], u[na : na + nr]
        beta = np.zeros(self.n_full, dtype=np.float64)
        if self.n_a > 0:
            beta[self.A_slice] = embed_monotone_sumzero(u_A)
        if self.n_r > 0:
            beta[self.R_slice] = embed_monotone_sumzero(u_R)
        return beta

    def extract(self, beta: np.ndarray) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64).ravel()
        parts = []
        if self.n_a > 0:
            parts.append(extract_deltas(beta[self.A_slice]))
        if self.n_r > 0:
            parts.append(extract_deltas(beta[self.R_slice]))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)

    def chain_grad(self, g_full: np.ndarray, u: np.ndarray) -> np.ndarray:
        g = np.asarray(g_full, dtype=np.float64).ravel()
        out = []
        if self.n_a > 1:
            out.append(self.Ja.T @ g[self.A_slice])
        if self.n_r > 1:
            out.append(self.Jr.T @ g[self.R_slice])
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float64)


def build_freemap_tree(spec: ItemModelSpec) -> TreeFreeMap:
    n_a = int(spec.n_a)
    n_r = int(spec.n_r)
    return TreeFreeMap(
        n_full=int(spec.n_params),
        A_slice=spec.A_slice,
        R_slice=spec.R_slice,
        n_a=n_a,
        n_r=n_r,
        Ja=jacobian_monotone_sumzero(n_a) if n_a >= 2 else np.zeros((0, 0)),
        Jr=jacobian_monotone_sumzero(n_r) if n_r >= 2 else np.zeros((0, 0)),
    )


def free_bounds_tree(spec: ItemModelSpec, fmap: TreeFreeMap) -> List[Tuple[float | None, float | None]]:
    na = max(spec.n_a - 1, 0)
    nr = max(spec.n_r - 1, 0)
    lo = (0.0, None)
    return [lo] * na + [lo] * nr
