"""Free parameters for IRTree: monotone sum-zero A_s, W_s, R_r."""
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
class IRTreeFreeMap:
    """u = [u_A, u_W, u_R] → full β = [A, W, R]."""

    n_full: int
    A_slice: slice
    W_slice: slice
    R_slice: slice
    n_a: int
    n_w: int
    n_r: int
    Ja: np.ndarray
    Jw: np.ndarray
    Jr: np.ndarray

    @property
    def n_free(self) -> int:
        return (
            max(self.n_a - 1, 0)
            + max(self.n_w - 1, 0)
            + max(self.n_r - 1, 0)
        )

    @property
    def free_idx(self) -> np.ndarray:
        return np.arange(self.n_free, dtype=np.int64)

    def embed(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64).ravel()
        na = max(self.n_a - 1, 0)
        nw = max(self.n_w - 1, 0)
        nr = max(self.n_r - 1, 0)
        u_A, u_W, u_R = u[:na], u[na : na + nw], u[na + nw : na + nw + nr]
        beta = np.zeros(self.n_full, dtype=np.float64)
        if self.n_a > 0:
            beta[self.A_slice] = embed_monotone_sumzero(u_A)
        if self.n_w > 0:
            beta[self.W_slice] = embed_monotone_sumzero(u_W)
        if self.n_r > 0:
            beta[self.R_slice] = embed_monotone_sumzero(u_R)
        return beta

    def extract(self, beta: np.ndarray) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64).ravel()
        parts = []
        if self.n_a > 0:
            parts.append(extract_deltas(beta[self.A_slice]))
        if self.n_w > 0:
            parts.append(extract_deltas(beta[self.W_slice]))
        if self.n_r > 0:
            parts.append(extract_deltas(beta[self.R_slice]))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)

    def chain_grad(self, g_full: np.ndarray, u: np.ndarray) -> np.ndarray:
        g = np.asarray(g_full, dtype=np.float64).ravel()
        out = []
        if self.n_a > 1:
            out.append(self.Ja.T @ g[self.A_slice])
        if self.n_w > 1:
            out.append(self.Jw.T @ g[self.W_slice])
        if self.n_r > 1:
            out.append(self.Jr.T @ g[self.R_slice])
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float64)


def build_freemap_irtree(spec: ItemModelSpec) -> IRTreeFreeMap:
    n_a = int(spec.n_a)
    n_w = int(spec.n_w)
    n_r = int(spec.n_r)
    return IRTreeFreeMap(
        n_full=int(spec.n_params),
        A_slice=spec.A_slice,
        W_slice=spec.W_slice,
        R_slice=spec.R_slice,
        n_a=n_a,
        n_w=n_w,
        n_r=n_r,
        Ja=jacobian_monotone_sumzero(n_a) if n_a >= 2 else np.zeros((0, 0)),
        Jw=jacobian_monotone_sumzero(n_w) if n_w >= 2 else np.zeros((0, 0)),
        Jr=jacobian_monotone_sumzero(n_r) if n_r >= 2 else np.zeros((0, 0)),
    )


def free_bounds_irtree(spec: ItemModelSpec, fmap: IRTreeFreeMap) -> List[Tuple[float | None, float | None]]:
    na = max(spec.n_a - 1, 0)
    nw = max(spec.n_w - 1, 0)
    nr = max(spec.n_r - 1, 0)
    lo = (0.0, None)
    return [lo] * na + [lo] * nw + [lo] * nr
