"""Freemap for SCRM-rSr / SCRM-hSh: θ-loading = shared ρ_key + within-s ε.

β = [b_u | A_s | ρ_key | ε_u]
  η_u = b_u + A_s γ + (ρ_{key(u)} + ε_u) θ

Constraints
  - b sum-zero; A monotone sum-zero
  - ρ monotone sum-zero on global key grid (r or h)
  - ε sum-zero within each s; ε≡0 on singleton-s blocks
  - ε free params unbounded (signed within-s corrections)

Nests SCRM-r / SCRM-h at ε≡0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from estimators.scrm_r.reparam import FreeMap
from estimators.scrm_r.reparam_ar import (
    embed_monotone_sumzero,
    extract_deltas,
    jacobian_monotone_sumzero,
)


def build_b_sumzero_map(S: int) -> FreeMap:
    S = int(S)
    if S < 2:
        return FreeMap(
            n_full=max(S, 0),
            free_idx=np.zeros(0, dtype=np.int64),
            fixed_idx=np.zeros(0, dtype=np.int64),
            fixed_val=np.zeros(0, dtype=np.float64),
            sumzero=[],
        )
    keep = np.arange(S - 1, dtype=np.int64)
    drop = S - 1
    return FreeMap(
        n_full=S,
        free_idx=keep,
        fixed_idx=np.zeros(0, dtype=np.int64),
        fixed_val=np.zeros(0, dtype=np.float64),
        sumzero=[(keep, drop)],
    )


@dataclass
class WithinGroup:
    s: int
    state_idx: np.ndarray
    keys: np.ndarray


@dataclass
class RhoEpsFreeMap:
    """u = [u_b, u_A, u_ρ, u_ε...] → β = [b | A | ρ | ε]."""

    n_full: int
    b_map: FreeMap
    b_slice: slice
    A_slice: slice
    rho_slice: slice
    eps_slice: slice
    n_a: int
    n_rho: int
    key_levels: np.ndarray
    key_index: np.ndarray
    groups: Tuple[WithinGroup, ...]
    Ja: np.ndarray
    Jr: np.ndarray

    @property
    def n_free(self) -> int:
        n = int(self.b_map.free_idx.size) + max(self.n_a - 1, 0) + max(self.n_rho - 1, 0)
        for g in self.groups:
            n += max(int(g.state_idx.size) - 1, 0)
        return n

    @property
    def free_idx(self) -> np.ndarray:
        return np.arange(self.n_free, dtype=np.int64)

    def _split_u(self, u: np.ndarray):
        u = np.asarray(u, dtype=np.float64).ravel()
        nb = int(self.b_map.free_idx.size)
        na = max(self.n_a - 1, 0)
        nr = max(self.n_rho - 1, 0)
        u_b = u[:nb]
        u_A = u[nb : nb + na]
        u_rho = u[nb + na : nb + na + nr]
        rest = u[nb + na + nr :]
        parts: List[np.ndarray] = []
        o = 0
        for g in self.groups:
            ninc = max(int(g.state_idx.size) - 1, 0)
            parts.append(rest[o : o + ninc])
            o += ninc
        return u_b, u_A, u_rho, parts

    def _embed_eps(self, u_parts: Sequence[np.ndarray]) -> np.ndarray:
        S = int(self.eps_slice.stop - self.eps_slice.start)
        eps = np.zeros(S, dtype=np.float64)
        for g, u_g in zip(self.groups, u_parts):
            m = int(g.state_idx.size)
            if m < 2 or u_g.size == 0:
                continue
            e = np.zeros(m, dtype=np.float64)
            e[: m - 1] = np.asarray(u_g, dtype=np.float64)
            e[m - 1] = -float(e[: m - 1].sum())
            eps[g.state_idx] = e
        return eps

    def embed(self, u: np.ndarray) -> np.ndarray:
        u_b, u_A, u_rho, u_parts = self._split_u(u)
        beta = np.zeros(self.n_full, dtype=np.float64)
        beta[self.b_slice] = self.b_map.embed(u_b)
        if self.n_a > 0:
            beta[self.A_slice] = embed_monotone_sumzero(u_A)
        if self.n_rho > 0:
            beta[self.rho_slice] = embed_monotone_sumzero(u_rho)
        beta[self.eps_slice] = self._embed_eps(u_parts)
        return beta

    def extract(self, beta: np.ndarray) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64).ravel()
        parts = [self.b_map.extract(beta[self.b_slice])]
        if self.n_a > 0:
            parts.append(extract_deltas(beta[self.A_slice]))
        if self.n_rho > 0:
            parts.append(extract_deltas(beta[self.rho_slice]))
        eps = beta[self.eps_slice]
        for g in self.groups:
            m = int(g.state_idx.size)
            if m < 2:
                continue
            parts.append(eps[g.state_idx][: m - 1].copy())
        return np.concatenate(parts)

    def chain_grad(self, g_full: np.ndarray, u: np.ndarray | None = None) -> np.ndarray:
        del u
        g = np.asarray(g_full, dtype=np.float64).ravel()
        out = [self.b_map.chain_grad(g[self.b_slice])]
        if self.n_a > 1:
            out.append(self.Ja.T @ g[self.A_slice])
        if self.n_rho > 1:
            out.append(self.Jr.T @ g[self.rho_slice])
        g_eps = g[self.eps_slice]
        for gblk in self.groups:
            m = int(gblk.state_idx.size)
            if m < 2:
                continue
            ge = g_eps[gblk.state_idx]
            # e[:m-1]=u, e[m-1]=-sum(u) ⇒ ∂Q/∂u_j = ge_j - ge_{m-1}
            out.append(ge[: m - 1] - ge[m - 1])
        return np.concatenate(out)

    def loading(self, beta: np.ndarray) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64).ravel()
        return beta[self.rho_slice][self.key_index] + beta[self.eps_slice]


# Alias expected by mstep wiring
WithinSFreeMap = RhoEpsFreeMap


def build_within_groups(
    s_vals: np.ndarray,
    keys: np.ndarray,
) -> Tuple[WithinGroup, ...]:
    s_vals = np.asarray(s_vals, dtype=np.int64).ravel()
    keys = np.asarray(keys, dtype=np.int64).ravel()
    groups: List[WithinGroup] = []
    for s in sorted(set(s_vals.tolist())):
        idx = np.flatnonzero(s_vals == s)
        order = np.argsort(keys[idx], kind="mergesort")
        idx_ord = idx[order]
        groups.append(
            WithinGroup(
                s=int(s),
                state_idx=idx_ord.astype(np.int64),
                keys=keys[idx_ord].astype(np.int64),
            )
        )
    return tuple(groups)


def build_freemap_rho_eps(
    *,
    n_params: int,
    b_slice: slice,
    A_slice: slice,
    rho_slice: slice,
    eps_slice: slice,
    n_a: int,
    key_levels: np.ndarray,
    key_index: np.ndarray,
    groups: Sequence[WithinGroup],
) -> RhoEpsFreeMap:
    n_rho = int(np.asarray(key_levels).size)
    return RhoEpsFreeMap(
        n_full=int(n_params),
        b_map=build_b_sumzero_map(b_slice.stop - b_slice.start),
        b_slice=b_slice,
        A_slice=A_slice,
        rho_slice=rho_slice,
        eps_slice=eps_slice,
        n_a=int(n_a),
        n_rho=n_rho,
        key_levels=np.asarray(key_levels, dtype=np.int64),
        key_index=np.asarray(key_index, dtype=np.int64),
        groups=tuple(groups),
        Ja=jacobian_monotone_sumzero(n_a) if n_a >= 2 else np.zeros((0, 0)),
        Jr=jacobian_monotone_sumzero(n_rho) if n_rho >= 2 else np.zeros((0, 0)),
    )


def free_bounds_within(fmap: RhoEpsFreeMap) -> List[Tuple[float | None, float | None]]:
    nb = int(fmap.b_map.free_idx.size)
    na = max(fmap.n_a - 1, 0)
    nr = max(fmap.n_rho - 1, 0)
    n_eps = fmap.n_free - nb - na - nr
    lo = (0.0, None)
    return [(None, None)] * nb + [lo] * na + [lo] * nr + [(None, None)] * n_eps


def build_freemap_within(**kwargs):
    """Compatibility wrapper."""
    return build_freemap_rho_eps(
        n_params=kwargs["n_params"],
        b_slice=kwargs["b_slice"],
        A_slice=kwargs["A_slice"],
        rho_slice=kwargs["rho_slice"],
        eps_slice=kwargs["eps_slice"],
        n_a=kwargs["n_a"],
        key_levels=kwargs["key_levels"],
        key_index=kwargs["key_index"],
        groups=kwargs["groups"],
    )


def decompose_L_to_rho_eps(
    L: np.ndarray,
    groups: Sequence[WithinGroup],
) -> Dict[str, np.ndarray | Dict[int, float]]:
    L = np.asarray(L, dtype=np.float64).ravel()
    key_to_vals: Dict[int, List[float]] = {}
    for g in groups:
        for j, key in zip(g.state_idx.tolist(), g.keys.tolist()):
            key_to_vals.setdefault(int(key), []).append(float(L[j]))
    rho = {k: float(np.mean(v)) for k, v in sorted(key_to_vals.items())}
    eps = np.zeros_like(L)
    key_of = np.zeros(L.size, dtype=np.int64)
    for g in groups:
        for j, key in zip(g.state_idx.tolist(), g.keys.tolist()):
            key_of[j] = int(key)
            eps[j] = L[j] - rho[int(key)]
    return {"rho": rho, "eps": eps, "key_of": key_of}
