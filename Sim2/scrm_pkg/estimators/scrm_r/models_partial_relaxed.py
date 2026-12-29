"""SCRM-r with selected R-channel increments released from monotonicity."""
from __future__ import annotations

from typing import Sequence, Tuple

from estimators.scrm_r.models_ar import SCRM_rSpec


class SCRM_rPartialRelaxedSpec(SCRM_rSpec):
    name = "SCRM-r-partial-relaxed"

    def __init__(self, m, n, states, *, unrestricted_r_increments=()):
        super().__init__(m, n, states)
        self.r_unrestricted_increment_indices = tuple(
            sorted(set(int(index) for index in unrestricted_r_increments))
        )
        invalid = [
            index
            for index in self.r_unrestricted_increment_indices
            if index < 0 or index >= max(self.n_r - 1, 0)
        ]
        if invalid:
            raise ValueError(f"invalid R increment indices: {invalid}")


def make_scrm_r_partial_relaxed_specs(
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    unrestricted_by_item: Sequence[Sequence[int]],
):
    if len(unrestricted_by_item) != len(m_design):
        raise ValueError("unrestricted_by_item must have one entry per item")
    return [
        SCRM_rPartialRelaxedSpec(
            int(m),
            int(n),
            states,
            unrestricted_r_increments=indices,
        )
        for m, n, states, indices in zip(
            m_design, n_design, state_design, unrestricted_by_item
        )
    ]
