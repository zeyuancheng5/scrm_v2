"""Freemap for SCRM-rm: θ-loading = ρ_r * e_s.

Identification: e_{s_min} ≡ 1; remaining e_s ≥ 0 free.
Nests SCRM-r at all e_s ≡ 1.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from estimators.scrm_r.reparam import FreeMap
from estimators.scrm_r.reparam_ar import (
    embed_monotone_sumzero,
    extract_deltas,
    jacobian_monotone_sumzero,
)
from estimators.scrm_r.reparam_within import build_b_sumzero_map


@dataclass
class RhoESFreeMap:
    """u = [u_b, u_A, u_ρ, u_e_free] → β = [b | A | ρ | e_s]."""

    n_full: int
    b_map: FreeMap
    b_slice: slice
    A_slice: slice
    rho_slice: slice
    e_slice: slice
    n_a: int
    n_rho: int
    s_levels: np.ndarray
    free_mask: np.ndarray  # length n_e; False at s_min (e=1)
    Ja: np.ndarray
    Jr: np.ndarray

    @property
    def n_e(self) -> int:
        return int(self.s_levels.size)

    @property
    def n_e_free(self) -> int:
        return int(self.free_mask.sum())

    @property
    def n_free(self) -> int:
        return (
            int(self.b_map.free_idx.size)
            + max(self.n_a - 1, 0)
            + max(self.n_rho - 1, 0)
            + self.n_e_free
        )

    @property
    def free_idx(self) -> np.ndarray:
        return np.arange(self.n_free, dtype=np.int64)

    def _split_u(self, u: np.ndarray):
        u = np.asarray(u, dtype=np.float64).ravel()
        nb = int(self.b_map.free_idx.size)
        na = max(self.n_a - 1, 0)
        nr = max(self.n_rho - 1, 0)
        nf = self.n_e_free
        return (
            u[:nb],
            u[nb : nb + na],
            u[nb + na : nb + na + nr],
            u[nb + na + nr : nb + na + nr + nf],
        )

    def embed(self, u: np.ndarray) -> np.ndarray:
        u_b, u_A, u_rho, u_e = self._split_u(u)
        beta = np.zeros(self.n_full, dtype=np.float64)
        beta[self.b_slice] = self.b_map.embed(u_b)
        if self.n_a > 0:
            beta[self.A_slice] = embed_monotone_sumzero(u_A)
        if self.n_rho > 0:
            beta[self.rho_slice] = embed_monotone_sumzero(u_rho)
        e = np.ones(self.n_e, dtype=np.float64)
        e[self.free_mask] = np.maximum(u_e, 0.0)
        beta[self.e_slice] = e
        return beta

    def extract(self, beta: np.ndarray) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64).ravel()
        parts = [self.b_map.extract(beta[self.b_slice])]
        if self.n_a > 0:
            parts.append(extract_deltas(beta[self.A_slice]))
        if self.n_rho > 0:
            parts.append(extract_deltas(beta[self.rho_slice]))
        e = beta[self.e_slice]
        parts.append(np.maximum(e[self.free_mask], 0.0).copy())
        return np.concatenate(parts)

    def chain_grad(self, g_full: np.ndarray, u: np.ndarray | None = None) -> np.ndarray:
        del u
        g = np.asarray(g_full, dtype=np.float64).ravel()
        out = [self.b_map.chain_grad(g[self.b_slice])]
        if self.n_a > 1:
            out.append(self.Ja.T @ g[self.A_slice])
        if self.n_rho > 1:
            out.append(self.Jr.T @ g[self.rho_slice])
        out.append(g[self.e_slice][self.free_mask].copy())
        return np.concatenate(out)


def build_freemap_rho_e_s(
    *,
    n_params: int,
    b_slice: slice,
    A_slice: slice,
    rho_slice: slice,
    e_slice: slice,
    n_a: int,
    s_levels: np.ndarray,
    free_mask: np.ndarray,
    n_rho: int,
) -> RhoESFreeMap:
    return RhoESFreeMap(
        n_full=int(n_params),
        b_map=build_b_sumzero_map(b_slice.stop - b_slice.start),
        b_slice=b_slice,
        A_slice=A_slice,
        rho_slice=rho_slice,
        e_slice=e_slice,
        n_a=int(n_a),
        n_rho=int(n_rho),
        s_levels=np.asarray(s_levels, dtype=np.int64),
        free_mask=np.asarray(free_mask, dtype=bool),
        Ja=jacobian_monotone_sumzero(n_a) if n_a >= 2 else np.zeros((0, 0)),
        Jr=jacobian_monotone_sumzero(n_rho) if n_rho >= 2 else np.zeros((0, 0)),
    )


def free_bounds_srm(fmap: RhoESFreeMap) -> List[Tuple[float | None, float | None]]:
    nb = int(fmap.b_map.free_idx.size)
    na = max(fmap.n_a - 1, 0)
    nr = max(fmap.n_rho - 1, 0)
    nf = fmap.n_e_free
    lo = (0.0, None)
    return [(None, None)] * nb + [lo] * na + [lo] * nr + [lo] * nf
