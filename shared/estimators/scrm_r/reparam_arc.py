"""Freemap for SCRM-rC: SCRM-r + scalar interaction κ (c·A·R·γθ)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from estimators.scrm_r.reparam import FreeMap
from estimators.scrm_r.reparam_ar import (
    build_b_sumzero_map,
    embed_monotone_sumzero,
    extract_deltas,
    jacobian_monotone_sumzero,
)


@dataclass
class ARcFreeMap:
    """u = [u_b, u_A, u_R, (κ)] → β = [b | A | R | κ].

    If kappa_free is False, κ is held at kappa_fixed and omitted from u.
    """

    n_full: int
    b_map: FreeMap
    b_slice: slice
    A_slice: slice
    R_slice: slice
    c_index: int
    n_a: int
    n_r: int
    Ja: np.ndarray
    Jr: np.ndarray
    kappa_free: bool = True
    kappa_fixed: float = 0.0

    @property
    def n_free(self) -> int:
        base = int(self.b_map.free_idx.size) + max(self.n_a - 1, 0) + max(self.n_r - 1, 0)
        return base + int(self.kappa_free)

    @property
    def free_idx(self) -> np.ndarray:
        return np.arange(self.n_free, dtype=np.int64)

    def _split(self, u: np.ndarray):
        u = np.asarray(u, dtype=np.float64).ravel()
        nb = int(self.b_map.free_idx.size)
        na = max(self.n_a - 1, 0)
        nr = max(self.n_r - 1, 0)
        u_b = u[:nb]
        u_A = u[nb : nb + na]
        u_R = u[nb + na : nb + na + nr]
        if self.kappa_free:
            kappa = float(u[nb + na + nr])
        else:
            kappa = float(self.kappa_fixed)
        return u_b, u_A, u_R, kappa

    def embed(self, u: np.ndarray) -> np.ndarray:
        u_b, u_A, u_R, kappa = self._split(u)
        beta = np.zeros(self.n_full, dtype=np.float64)
        beta[self.b_slice] = self.b_map.embed(u_b)
        if self.n_a > 0:
            beta[self.A_slice] = embed_monotone_sumzero(u_A)
        if self.n_r > 0:
            beta[self.R_slice] = embed_monotone_sumzero(u_R)
        beta[self.c_index] = kappa
        return beta

    def extract(self, beta: np.ndarray) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64).ravel()
        parts = [self.b_map.extract(beta[self.b_slice])]
        if self.n_a > 0:
            parts.append(extract_deltas(beta[self.A_slice]))
        if self.n_r > 0:
            parts.append(extract_deltas(beta[self.R_slice]))
        if self.kappa_free:
            parts.append(np.array([beta[self.c_index]], dtype=np.float64))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)

    def chain_grad(self, g_full: np.ndarray, u: np.ndarray | None = None) -> np.ndarray:
        del u
        g = np.asarray(g_full, dtype=np.float64).ravel()
        out = [self.b_map.chain_grad(g[self.b_slice])]
        if self.n_a > 1:
            out.append(self.Ja.T @ g[self.A_slice])
        if self.n_r > 1:
            out.append(self.Jr.T @ g[self.R_slice])
        if self.kappa_free:
            out.append(np.array([g[self.c_index]], dtype=np.float64))
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float64)


def build_freemap_arc(
    *,
    n_params: int,
    b_slice: slice,
    A_slice: slice,
    R_slice: slice,
    c_index: int,
    n_b: int,
    n_a: int,
    n_r: int,
    kappa_free: bool = True,
    kappa_fixed: float = 0.0,
) -> ARcFreeMap:
    return ARcFreeMap(
        n_full=int(n_params),
        b_map=build_b_sumzero_map(n_b),
        b_slice=b_slice,
        A_slice=A_slice,
        R_slice=R_slice,
        c_index=int(c_index),
        n_a=int(n_a),
        n_r=int(n_r),
        Ja=jacobian_monotone_sumzero(n_a) if n_a >= 2 else np.zeros((0, 0)),
        Jr=jacobian_monotone_sumzero(n_r) if n_r >= 2 else np.zeros((0, 0)),
        kappa_free=bool(kappa_free),
        kappa_fixed=float(kappa_fixed),
    )


def free_bounds_arc(fmap: ARcFreeMap) -> List[Tuple[Optional[float], Optional[float]]]:
    nb = int(fmap.b_map.free_idx.size)
    na = max(fmap.n_a - 1, 0)
    nr = max(fmap.n_r - 1, 0)
    lo = (0.0, None)
    bounds: List[Tuple[Optional[float], Optional[float]]] = (
        [(None, None)] * nb + [lo] * na + [lo] * nr
    )
    if fmap.kappa_free:
        bounds.append((None, None))
    return bounds
