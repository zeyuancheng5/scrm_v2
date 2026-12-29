"""Free parameters for SCRM-h: b sum-zero + monotone sum-zero A/C via nonnegative increments."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from estimators.scrm_h.reparam import FreeMap
from estimators.scrm_h.spec import ItemModelSpec
from estimators.scrm_r.reparam_ar import (
    embed_monotone_sumzero,
    extract_deltas,
    init_monotone_sumzero_channel,
    jacobian_monotone_sumzero,
    sample_monotone_sumzero,
)


def build_b_sumzero_map(S: int) -> FreeMap:
    """Sum-zero embedding for b_1..b_S (S-1 free)."""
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
class ACFreeMap:
    """u = [u_b, u_A, u_C] → full β with b,A,C sum-zero and monotone A,C."""

    n_full: int
    b_map: FreeMap
    b_slice: slice
    A_slice: slice
    C_slice: slice
    n_a: int
    n_c: int
    Ja: np.ndarray
    Jc: np.ndarray

    @property
    def n_free(self) -> int:
        return int(self.b_map.free_idx.size) + max(self.n_a - 1, 0) + max(self.n_c - 1, 0)

    @property
    def free_idx(self) -> np.ndarray:
        return np.arange(self.n_free, dtype=np.int64)

    def embed(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64).ravel()
        nb = self.b_map.free_idx.size
        na = max(self.n_a - 1, 0)
        nc = max(self.n_c - 1, 0)
        u_b, u_A, u_C = u[:nb], u[nb : nb + na], u[nb + na : nb + na + nc]
        beta = np.zeros(self.n_full, dtype=np.float64)
        beta[self.b_slice] = self.b_map.embed(u_b)
        if self.n_a > 0:
            beta[self.A_slice] = embed_monotone_sumzero(u_A)
        if self.n_c > 0:
            beta[self.C_slice] = embed_monotone_sumzero(u_C)
        return beta

    def extract(self, beta: np.ndarray) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64).ravel()
        parts = [self.b_map.extract(beta[self.b_slice])]
        if self.n_a > 0:
            parts.append(extract_deltas(beta[self.A_slice]))
        if self.n_c > 0:
            parts.append(extract_deltas(beta[self.C_slice]))
        return np.concatenate(parts)

    def chain_grad(self, g_full: np.ndarray, u: np.ndarray) -> np.ndarray:
        g = np.asarray(g_full, dtype=np.float64).ravel()
        g_b = self.b_map.chain_grad(g[self.b_slice])
        out = [g_b]
        if self.n_a > 1:
            out.append(self.Ja.T @ g[self.A_slice])
        if self.n_c > 1:
            out.append(self.Jc.T @ g[self.C_slice])
        return np.concatenate(out)


def build_freemap_ar(spec: ItemModelSpec) -> ACFreeMap:
    S = int(spec.S)
    n_a = int(spec.n_a)
    n_c = int(spec.n_c)
    return ACFreeMap(
        n_full=int(spec.n_params),
        b_map=build_b_sumzero_map(S),
        b_slice=spec.b_slice,
        A_slice=spec.A_slice,
        C_slice=spec.C_slice,
        n_a=n_a,
        n_c=n_c,
        Ja=jacobian_monotone_sumzero(n_a) if n_a >= 2 else np.zeros((0, 0)),
        Jc=jacobian_monotone_sumzero(n_c) if n_c >= 2 else np.zeros((0, 0)),
    )


def free_bounds_ar(spec: ItemModelSpec, fmap: ACFreeMap) -> List[Tuple[float | None, float | None]]:
    nb = fmap.b_map.free_idx.size
    na = max(spec.n_a - 1, 0)
    nc = max(spec.n_c - 1, 0)
    lo = (0.0, None)
    return [(None, None)] * nb + [lo] * na + [lo] * nc
