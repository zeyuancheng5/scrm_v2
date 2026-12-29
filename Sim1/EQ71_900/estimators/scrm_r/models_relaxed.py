"""SCRM-r with sum-zero but unrestricted channel-level sequences."""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from estimators.scrm_r.models_ar import SCRM_rSpec
from estimators.scrm_r.reparam import FreeMap


def _sumzero_freemap(spec: SCRM_rSpec) -> FreeMap:
    blocked = np.zeros(spec.n_params, dtype=bool)
    groups = []
    for channel_slice in (spec.b_slice, spec.A_slice, spec.R_slice):
        indices = np.arange(channel_slice.start, channel_slice.stop, dtype=np.int64)
        if indices.size < 2:
            continue
        keep = indices[:-1]
        drop = int(indices[-1])
        blocked[drop] = True
        groups.append((keep, drop))
    return FreeMap(
        n_full=spec.n_params,
        free_idx=np.flatnonzero(~blocked).astype(np.int64),
        fixed_idx=np.zeros(0, dtype=np.int64),
        fixed_val=np.zeros(0, dtype=np.float64),
        sumzero=groups,
    )


class SCRM_rRelaxedSpec(SCRM_rSpec):
    """Same linear predictor as SCRM-r, without monotonicity inequalities."""

    name = "SCRM-r-relaxed"

    def build_freemap(self) -> FreeMap:
        return _sumzero_freemap(self)

    def channel_curves(self, beta: np.ndarray):
        curves = super().channel_curves(beta)
        curves["A_increments"] = np.diff(np.asarray(beta)[self.A_slice])
        curves["R_increments"] = np.diff(np.asarray(beta)[self.R_slice])
        return curves


def make_scrm_r_relaxed_specs(
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
):
    return [
        SCRM_rRelaxedSpec(int(m), int(n), states)
        for m, n, states in zip(m_design, n_design, state_design)
    ]
