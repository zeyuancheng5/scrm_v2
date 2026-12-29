"""Sparse-state diagnostics for S1.

Pilot finding: with rare-cell ≤0.5%, nearly every item has ≥1 rare cell when
S is moderate/large, so q=#rare-items/N almost always >20% (all L3).

Formal stratification therefore uses **empty_rate** (empty cells / all design
cells), which still tracks sparsity but spreads across L0–L3 under current DGP.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np


def rare_item_fraction(
    response_index: np.ndarray,
    state_design: Sequence[Sequence[Tuple[int, int]]],
    rare_prop: float = 0.005,
) -> Dict[str, float]:
    """
    Diagnostics:
      - rare cell: count/P ≤ rare_prop (includes empty)
      - q_item: (# items with ≥1 rare cell) / N   [often high]
      - empty_rate: (# empty cells) / (# design cells)
      - layer: based on empty_rate cutoffs (see layer_from_empty_rate)
    """
    P, N = response_index.shape
    thr = rare_prop * P
    n_rare_items = 0
    n_rare_cells = 0
    n_empty = 0
    n_cells = 0
    for i in range(N):
        S = len(state_design[i])
        c = np.bincount(response_index[:, i], minlength=S)
        n_cells += S
        n_empty += int((c == 0).sum())
        rare = c <= thr
        n_rare_cells += int(rare.sum())
        if rare.any():
            n_rare_items += 1
    q_item = n_rare_items / max(N, 1)
    empty_rate = float(n_empty / max(n_cells, 1))
    layer = layer_from_empty_rate(empty_rate)
    return {
        "q": float(q_item),  # legacy name = item-rare fraction
        "q_item": float(q_item),
        "empty_rate": empty_rate,
        "layer": layer,
        "n_rare_items": int(n_rare_items),
        "n_rare_cells": int(n_rare_cells),
        "n_empty": int(n_empty),
        "n_cells": int(n_cells),
    }


def layer_from_empty_rate(empty_rate: float) -> str:
    """
    Cutoffs from pilot_full under b-scale U(0.5,1.5):
      L0 ≤0.5%, L1 ≤1%, L2 ≤2%, else L3.

    Old 3/6/12% cutoffs put ~99% of draws in L0 (max empty_rate≈5%).
    At P=500 the 0.5/1/2% cuts give roughly L0≈42%, L1≈24%, L2≈25%, L3≈9%.
    Formal S1 should preferentially thicken small-P / n=6 cells for L3.
    """
    e = float(empty_rate)
    if e <= 0.005:
        return "L0"
    if e <= 0.01:
        return "L1"
    if e <= 0.02:
        return "L2"
    return "L3"
