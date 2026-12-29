"""Freemap for SCRM-rs: θ-loading = ρ_r + ε_s.

Identification (user's scheme):
  For each r, let s_min(r) = min{s : state (s,·) has that r}.
  Then ε_{s_min(r)} ≡ 0.  If a level s is the min-s anchor for any r, it is fixed at 0.
  Remaining s have one free ε_s (same for all r within that s).

Nests SCRM-r at all free ε_s = 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from estimators.scrm_r.reparam import FreeMap
from estimators.scrm_r.reparam_ar import (
    embed_monotone_sumzero,
    extract_deltas,
    jacobian_monotone_sumzero,
)
from estimators.scrm_r.reparam_within import build_b_sumzero_map


def anchor_s_by_key(
    s_vals: np.ndarray,
    key_vals: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each key (r or h), pin ε at the smallest s carrying that key.

    Note: with Σ_key ρ_key = 0 (or Σ C_h = 0), this is *over*-anchoring for
    additive L = ρ+ε_s — it zeros several ε_s as restrictions, not minimal ID.
    Prefer ``anchor_s_min_only`` for SCRM-hs / a minimally identified ε_s model.
    """
    s_vals = np.asarray(s_vals, dtype=np.int64).ravel()
    key_vals = np.asarray(key_vals, dtype=np.int64).ravel()
    s_levels = np.array(sorted(set(s_vals.tolist())), dtype=np.int64)
    anchored = set()
    for key in sorted(set(key_vals.tolist())):
        s_k = s_vals[key_vals == key]
        anchored.add(int(s_k.min()))
    free_mask = np.array([int(s) not in anchored for s in s_levels], dtype=bool)
    return s_levels, free_mask


def anchor_s_min_only(s_vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Minimal level ID for L = C_h + ε_s (or ρ_r + ε_s) when Σ C (or Σ ρ) = 0:
    pin only ε_{s_min} ≡ 0 for the smallest s present in the item; all other ε free.

    (Σ C = 0 already kills the global C↔ε shift; one ε pin is for interpretation /
    a convenient origin. Pinning every key's min-s would over-restrict.)
    """
    s_vals = np.asarray(s_vals, dtype=np.int64).ravel()
    s_levels = np.array(sorted(set(s_vals.tolist())), dtype=np.int64)
    s_min = int(s_levels.min())
    free_mask = s_levels != s_min
    return s_levels, free_mask


# backward-compatible alias
anchor_s_by_r = anchor_s_by_key


@dataclass
class RhoEpsSFreeMap:
    """u = [u_b, u_A, u_ρ, u_ε_free] → β = [b | A | ρ | ε_s]."""

    n_full: int
    b_map: FreeMap
    b_slice: slice
    A_slice: slice
    rho_slice: slice
    eps_slice: slice
    n_a: int
    n_rho: int
    s_levels: np.ndarray
    s_index: np.ndarray  # length S → index into s_levels / eps
    free_mask: np.ndarray  # length n_eps
    Ja: np.ndarray
    Jr: np.ndarray

    @property
    def n_eps(self) -> int:
        return int(self.s_levels.size)

    @property
    def n_eps_free(self) -> int:
        return int(self.free_mask.sum())

    @property
    def n_free(self) -> int:
        return (
            int(self.b_map.free_idx.size)
            + max(self.n_a - 1, 0)
            + max(self.n_rho - 1, 0)
            + self.n_eps_free
        )

    @property
    def free_idx(self) -> np.ndarray:
        return np.arange(self.n_free, dtype=np.int64)

    def _split_u(self, u: np.ndarray):
        u = np.asarray(u, dtype=np.float64).ravel()
        nb = int(self.b_map.free_idx.size)
        na = max(self.n_a - 1, 0)
        nr = max(self.n_rho - 1, 0)
        nf = self.n_eps_free
        return (
            u[:nb],
            u[nb : nb + na],
            u[nb + na : nb + na + nr],
            u[nb + na + nr : nb + na + nr + nf],
        )

    def embed(self, u: np.ndarray) -> np.ndarray:
        u_b, u_A, u_rho, u_eps = self._split_u(u)
        beta = np.zeros(self.n_full, dtype=np.float64)
        beta[self.b_slice] = self.b_map.embed(u_b)
        if self.n_a > 0:
            beta[self.A_slice] = embed_monotone_sumzero(u_A)
        if self.n_rho > 0:
            beta[self.rho_slice] = embed_monotone_sumzero(u_rho)
        eps = np.zeros(self.n_eps, dtype=np.float64)
        eps[self.free_mask] = u_eps
        beta[self.eps_slice] = eps
        return beta

    def extract(self, beta: np.ndarray) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64).ravel()
        parts = [self.b_map.extract(beta[self.b_slice])]
        if self.n_a > 0:
            parts.append(extract_deltas(beta[self.A_slice]))
        if self.n_rho > 0:
            parts.append(extract_deltas(beta[self.rho_slice]))
        eps = beta[self.eps_slice]
        parts.append(eps[self.free_mask].copy())
        return np.concatenate(parts)

    def chain_grad(self, g_full: np.ndarray, u: np.ndarray | None = None) -> np.ndarray:
        del u
        g = np.asarray(g_full, dtype=np.float64).ravel()
        out = [self.b_map.chain_grad(g[self.b_slice])]
        if self.n_a > 1:
            out.append(self.Ja.T @ g[self.A_slice])
        if self.n_rho > 1:
            out.append(self.Jr.T @ g[self.rho_slice])
        out.append(g[self.eps_slice][self.free_mask].copy())
        return np.concatenate(out)


def build_freemap_rho_eps_s(
    *,
    n_params: int,
    b_slice: slice,
    A_slice: slice,
    rho_slice: slice,
    eps_slice: slice,
    n_a: int,
    s_levels: np.ndarray,
    s_index: np.ndarray,
    free_mask: np.ndarray,
    n_rho: int,
) -> RhoEpsSFreeMap:
    return RhoEpsSFreeMap(
        n_full=int(n_params),
        b_map=build_b_sumzero_map(b_slice.stop - b_slice.start),
        b_slice=b_slice,
        A_slice=A_slice,
        rho_slice=rho_slice,
        eps_slice=eps_slice,
        n_a=int(n_a),
        n_rho=int(n_rho),
        s_levels=np.asarray(s_levels, dtype=np.int64),
        s_index=np.asarray(s_index, dtype=np.int64),
        free_mask=np.asarray(free_mask, dtype=bool),
        Ja=jacobian_monotone_sumzero(n_a) if n_a >= 2 else np.zeros((0, 0)),
        Jr=jacobian_monotone_sumzero(n_rho) if n_rho >= 2 else np.zeros((0, 0)),
    )


def free_bounds_eps_s(fmap: RhoEpsSFreeMap) -> List[Tuple[float | None, float | None]]:
    nb = int(fmap.b_map.free_idx.size)
    na = max(fmap.n_a - 1, 0)
    nr = max(fmap.n_rho - 1, 0)
    nf = fmap.n_eps_free
    lo = (0.0, None)
    return [(None, None)] * nb + [lo] * na + [lo] * nr + [(None, None)] * nf
