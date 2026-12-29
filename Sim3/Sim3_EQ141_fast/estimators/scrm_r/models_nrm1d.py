"""1D-NRM specification implemented as 2D-NRM with the second slope block pinned to zero."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from estimators.scrm_r.models_nrm2d import NRM2D_UnrestrictedSpec
from estimators.scrm_r.reparam import FreeMap


class NRM1D_InGridSpec(NRM2D_UnrestrictedSpec):
    """eta_u = b_u + a1_u * theta, sum_u b_u = sum_u a1_u = 0, a2_u == 0."""

    name = "1D-NRM-ingrid"

    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        super().__init__(m, n, states, fix_a2_0=False)
        self.name = "1D-NRM-ingrid"

    def n_free(self) -> int:
        return 2 * (self.S - 1)

    def build_freemap(self) -> FreeMap:
        S = self.S
        b_mem = np.arange(0, S - 1, dtype=np.int64)
        a1_mem = np.arange(S, 2 * S - 1, dtype=np.int64)
        a2_all = np.arange(2 * S, 3 * S, dtype=np.int64)
        free_idx = np.concatenate([b_mem, a1_mem])
        fm = FreeMap(
            n_full=self.n_params,
            free_idx=free_idx,
            fixed_idx=a2_all,
            fixed_val=np.zeros(a2_all.size, dtype=np.float64),
            sumzero=[(b_mem, S - 1), (a1_mem, 2 * S - 1)],
        )
        fm.bounds_free = [(-15.0, 15.0)] * int(free_idx.size)
        return fm

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        beta = super().init_param(response, kickoff_point)
        beta[self.a2_slice] = 0.0
        return beta


def make_nrm1d_ingrid_specs(
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
) -> List[NRM1D_InGridSpec]:
    n_items = len(m_design)
    return [
        NRM1D_InGridSpec(int(m_design[i]), int(n_design[i]), state_design[i])
        for i in range(n_items)
    ]
