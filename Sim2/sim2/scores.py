"""Traditional unidimensional score matrices for the R/`mirt` models.

The published Sim2 fitted three classical models, each to its own deterministic
recoding of the same combinatorial response:

    NRM       the raw response index (nominal, ``itemtype="nominal"``)
    DI-2PL    dichotomous item score: 1 only when every keyed option is chosen and
              no distractor is (``itemtype="2PL"``)
    TF-GPCM   multiple true/false score ``2h - s + (n - m)`` (``itemtype="gpcm"``)

These are pure functions of ``(s, h)`` read off the state design, so they can be
computed from ``response_index`` alone -- no fitting involved, and they are
bit-identical to ``sim/score_trad.py`` in the earlier package (same formulas, same
integer dtype).
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np


def state_to_sh(
    response_index: np.ndarray, state_design: Sequence[Sequence[Tuple[int, int]]]
) -> Tuple[np.ndarray, np.ndarray]:
    """``s`` (number selected) and ``h`` (number of them correct), each ``(P, N)``."""
    resp = np.asarray(response_index)
    P, N = resp.shape
    s = np.zeros((P, N), dtype=np.int64)
    h = np.zeros((P, N), dtype=np.int64)
    for i in range(N):
        arr = np.asarray(state_design[i], dtype=np.int64)
        sh = arr[resp[:, i]]
        s[:, i] = sh[:, 0]
        h[:, i] = sh[:, 1]
    return s, h


def score_di(s: np.ndarray, h: np.ndarray, m: int) -> np.ndarray:
    """Dichotomous: 1 iff all ``m`` correct options chosen and no distractor."""
    return ((h == m) & (s == m)).astype(np.int64)


def score_tf(s: np.ndarray, h: np.ndarray, m: int, n: int) -> np.ndarray:
    """Multiple true/false: ``2h - s + (n - m)``, the ``(n-m)`` distractors counted right."""
    return (2 * h - s + (n - m)).astype(np.int64)


def score_pm(s: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Plus/minus: ``max(2h - s, 0)`` (kept for completeness; not used in Sim2)."""
    return np.maximum(2 * h - s, 0).astype(np.int64)


def score_su(s: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Subset: ``h`` if nothing wrong is selected, else 0 (not used in Sim2)."""
    return np.where(s - h == 0, h, 0).astype(np.int64)


# itemtype -> (matrix builder, mirt itemtype)
BUILDERS = {
    "NRM": ("raw", "nominal"),
    "DI-2PL": ("DI", "2PL"),
    "TF-GPCM": ("TF", "gpcm"),
    "SU-GPCM": ("SU", "gpcm"),
    "PM-GPCM": ("PM", "gpcm"),
}


def build_matrices(
    response_index: np.ndarray,
    state_design: Sequence[Sequence[Tuple[int, int]]],
    m: int,
    n: int,
) -> Dict[str, np.ndarray]:
    """All recodings Sim2 can ask ``mirt`` to fit, as int32 matrices."""
    s, h = state_to_sh(response_index, state_design)
    return {
        "raw": np.asarray(response_index, dtype=np.int32),
        "DI": score_di(s, h, m).astype(np.int32, copy=False),
        "TF": score_tf(s, h, m, n).astype(np.int32, copy=False),
        "SU": score_su(s, h).astype(np.int32, copy=False),
        "PM": score_pm(s, h).astype(np.int32, copy=False),
    }


def matrix_for(
    model: str,
    response_index: np.ndarray,
    state_design: Sequence[Sequence[Tuple[int, int]]],
    m: int,
    n: int,
) -> np.ndarray:
    """The score matrix for one R model name (``NRM`` / ``DI-2PL`` / ``TF-GPCM``)."""
    key, _ = BUILDERS[model]
    return build_matrices(response_index, state_design, m, n)[key]


def itemtype_for(model: str) -> str:
    """The ``mirt`` itemtype string for one R model name."""
    return BUILDERS[model][1]
