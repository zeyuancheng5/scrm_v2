"""Sparse-state diagnostics: empty / rare (s,h) cells."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


def item_state_counts(
    response_index: np.ndarray,
    state_design: Sequence[Sequence[Tuple[int, int]]],
) -> List[np.ndarray]:
    P, N = response_index.shape
    out = []
    for i in range(N):
        S = len(state_design[i])
        c = np.bincount(response_index[:, i], minlength=S)
        out.append(c)
    return out


def sparse_metrics(
    response_index: np.ndarray,
    state_design: Sequence[Sequence[Tuple[int, int]]],
    rare_lt: int = 5,
) -> Dict[str, float]:
    counts = item_state_counts(response_index, state_design)
    total_states = sum(len(c) for c in counts)
    n_empty = sum(int((c == 0).sum()) for c in counts)
    n_rare = sum(int((c < rare_lt).sum()) for c in counts)
    empty_rates = [float((c == 0).mean()) for c in counts]
    return {
        "P": int(response_index.shape[0]),
        "N": int(response_index.shape[1]),
        "n_states_total": int(total_states),
        "n_empty": int(n_empty),
        "n_rare_lt": int(n_rare),
        "rare_threshold": int(rare_lt),
        "empty_rate_mean": float(np.mean(empty_rates)) if empty_rates else float("nan"),
        "empty_rate_max": float(np.max(empty_rates)) if empty_rates else float("nan"),
    }


def sparse_table(
    response_index: np.ndarray,
    state_design,
    tag: str = "",
    rare_lt: int = 5,
) -> pd.DataFrame:
    m = sparse_metrics(response_index, state_design, rare_lt=rare_lt)
    return pd.DataFrame([{"tag": tag, **m}])
