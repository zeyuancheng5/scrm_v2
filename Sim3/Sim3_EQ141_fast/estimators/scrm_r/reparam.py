"""Free-parameter embedding: drop fixed zeros and one coord per sum-to-zero group."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from estimators.scrm_r.spec import ItemModelSpec


@dataclass
class FreeMap:
    n_full: int
    free_idx: np.ndarray          # indices in full beta
    fixed_idx: np.ndarray
    fixed_val: np.ndarray
    # for each sum-zero group: (members, dropped_index)
    sumzero: List[Tuple[np.ndarray, int]]

    def embed(self, u: np.ndarray) -> np.ndarray:
        beta = np.zeros(self.n_full, dtype=np.float64)
        beta[self.free_idx] = u
        beta[self.fixed_idx] = self.fixed_val
        for members, drop in self.sumzero:
            beta[drop] = -float(np.sum(beta[members]))
        return beta

    def extract(self, beta: np.ndarray) -> np.ndarray:
        return np.asarray(beta, dtype=np.float64)[self.free_idx].copy()

    def chain_grad(self, g_full: np.ndarray) -> np.ndarray:
        """∂f/∂u from ∂f/∂beta under embedding (β = A u + c)."""
        g = np.asarray(g_full, dtype=np.float64).copy()
        for members, drop in self.sumzero:
            # beta[drop] = -sum(beta[members]); u includes members only
            g[members] = g[members] - g[drop]
        return g[self.free_idx]

    def jacobian(self) -> np.ndarray:
        """A = ∂β/∂u, shape (n_full, n_free)."""
        n_free = int(self.free_idx.shape[0])
        A = np.zeros((self.n_full, n_free), dtype=np.float64)
        for j, idx in enumerate(self.free_idx):
            A[int(idx), j] = 1.0
        free_pos = {int(idx): j for j, idx in enumerate(self.free_idx)}
        for members, drop in self.sumzero:
            for m in members:
                A[int(drop), free_pos[int(m)]] = -1.0
        return A

    def chain_hess(self, H_full: np.ndarray) -> np.ndarray:
        """H_u = Aᵀ H_β A for linear embedding β = A u + c."""
        A = self.jacobian()
        H = np.asarray(H_full, dtype=np.float64)
        return A.T @ H @ A


def build_freemap(spec: ItemModelSpec) -> FreeMap:
    n = int(spec.n_params)
    bounds = spec.bounds()
    fixed_idx = []
    fixed_val = []
    blocked = np.zeros(n, dtype=bool)
    for i, (lo, hi) in enumerate(bounds):
        if lo is not None and hi is not None and lo == hi:
            fixed_idx.append(i)
            fixed_val.append(float(lo))
            blocked[i] = True

    sumzero: List[Tuple[np.ndarray, int]] = []
    # known sum-zero slices
    for attr in (
        "b_slice",
        "d_slice",
        "_tau_slice",
        "_delta_slice",
        "alpha_slice",
        "beta_r_slice",
        "beta_h_slice",
    ):
        sl = getattr(spec, attr, None)
        if sl is None:
            continue
        members = np.arange(sl.start, sl.stop, dtype=np.int64)
        members = members[~blocked[members]]
        if members.size < 2:
            continue
        drop = int(members[-1])
        keep = members[:-1]
        blocked[drop] = True
        sumzero.append((keep, drop))

    # SCRM: sum tau and sum zeta
    if hasattr(spec, "_tau_slice") and hasattr(spec, "_zeta_slice"):
        pass  # handled above for _tau; zeta:
        sl = getattr(spec, "_zeta_slice", None)
        if sl is not None:
            members = np.arange(sl.start, sl.stop, dtype=np.int64)
            members = members[~blocked[members]]
            if members.size >= 2:
                drop = int(members[-1])
                keep = members[:-1]
                blocked[drop] = True
                sumzero.append((keep, drop))

    free_idx = np.nonzero(~blocked)[0].astype(np.int64)
    return FreeMap(
        n_full=n,
        free_idx=free_idx,
        fixed_idx=np.asarray(fixed_idx, dtype=np.int64),
        fixed_val=np.asarray(fixed_val, dtype=np.float64),
        sumzero=sumzero,
    )


def free_bounds(spec: ItemModelSpec, fmap: FreeMap) -> List[Tuple[Optional[float], Optional[float]]]:
    b = spec.bounds()
    return [b[i] for i in fmap.free_idx]
