"""Freemap for SCRM-r-Int: AR channels + free scalar W (interaction)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from estimators.scrm_r.reparam_ar import (
    ARFreeMap,
    build_freemap_ar,
    free_bounds_ar,
    free_bounds_ar_r_soft,
)
from estimators.scrm_r.spec import ItemModelSpec


@dataclass
class ARIntFreeMap(ARFreeMap):
    """u = [u_b, u_A, u_R, W] → full β."""

    W_slice: slice

    @property
    def n_free(self) -> int:
        return int(super().n_free) + 1

    def embed(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64).ravel()
        beta = super().embed(u[:-1])
        beta[self.W_slice.start] = float(u[-1])
        return beta

    def extract(self, beta: np.ndarray) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64).ravel()
        return np.concatenate([super().extract(beta), [float(beta[self.W_slice.start])]])

    def chain_grad(self, g_full: np.ndarray, u: np.ndarray) -> np.ndarray:
        g = np.asarray(g_full, dtype=np.float64).ravel()
        g_base = super().chain_grad(g, u)
        return np.concatenate([g_base, [float(g[self.W_slice.start])]])


def build_freemap_ar_int(spec: ItemModelSpec) -> ARIntFreeMap:
    base = build_freemap_ar(spec)
    return ARIntFreeMap(
        n_full=int(spec.n_params),
        b_map=base.b_map,
        b_slice=spec.b_slice,
        A_slice=spec.A_slice,
        R_slice=spec.R_slice,
        n_a=base.n_a,
        n_r=base.n_r,
        Ja=base.Ja,
        Jr=base.Jr,
        W_slice=spec.W_slice,
    )


def free_bounds_ar_int(
    spec: ItemModelSpec, fmap: ARIntFreeMap
) -> List[Tuple[float | None, float | None]]:
    return free_bounds_ar(spec, fmap) + [(None, None)]


def free_bounds_ar_int_r_soft(
    spec: ItemModelSpec, fmap: ARIntFreeMap
) -> List[Tuple[float | None, float | None]]:
    return free_bounds_ar_r_soft(spec, fmap) + [(None, None)]
