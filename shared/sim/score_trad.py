"""Traditional raw scores from (s,h): DI / SU / RP / PM / TF."""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

GPCM_METHODS: Tuple[str, ...] = ("DI", "SU", "RP", "PM", "TF")


def state_to_sh(
    response_index: np.ndarray, state_design: Sequence[Sequence[Tuple[int, int]]]
) -> Tuple[np.ndarray, np.ndarray]:
    """Return s,h arrays shape (P,N)."""
    P, N = response_index.shape
    s = np.zeros((P, N), dtype=np.int64)
    h = np.zeros((P, N), dtype=np.int64)
    for i in range(N):
        arr = np.asarray(state_design[i], dtype=np.int64)
        sh = arr[response_index[:, i]]
        s[:, i] = sh[:, 0]
        h[:, i] = sh[:, 1]
    return s, h


def score_DI(s: np.ndarray, h: np.ndarray, m: int) -> np.ndarray:
    """Dichotomous: 1 iff all correct selected and no distractors."""
    return ((h == m) & (s == m)).astype(np.int64)


def score_SU(s: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Subset: h if no distractor (w=0), else 0."""
    w = s - h
    return np.where(w == 0, h, 0).astype(np.int64)


def score_RP(s: np.ndarray, h: np.ndarray, m: int) -> np.ndarray:
    """Ripkey: h when no more than m options are selected, else 0."""
    return np.where(s <= m, h, 0).astype(np.int64)


def score_PM(s: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Plus/Minus: max(2h-s, 0)."""
    return np.maximum(2 * h - s, 0).astype(np.int64)


def score_TF(s: np.ndarray, h: np.ndarray, m: int, n: int) -> np.ndarray:
    """Multiple True/False: (2h-s) + (n-m)."""
    return (2 * h - s + (n - m)).astype(np.int64)


def person_mean_s_r(
    response_index: np.ndarray, state_design: Sequence[Sequence[Tuple[int, int]]]
) -> Tuple[np.ndarray, np.ndarray]:
    s, h = state_to_sh(response_index, state_design)
    r = 2 * h - s
    return s.mean(axis=1), r.mean(axis=1)


def build_score_matrix(
    response_index: np.ndarray,
    state_design,
    method: str,
    m: int,
    n: int,
) -> np.ndarray:
    s, h = state_to_sh(response_index, state_design)
    method = method.upper()
    if method == "DI":
        return score_DI(s, h, m)
    if method == "SU":
        return score_SU(s, h)
    if method == "RP":
        return score_RP(s, h, m)
    if method == "PM":
        return score_PM(s, h)
    if method == "TF":
        return score_TF(s, h, m, n)
    raise ValueError(f"Unknown method={method}; use one of {GPCM_METHODS}")


def build_score_matrix_mixed(
    response_index: np.ndarray,
    state_design,
    method: str,
    m_design: Sequence[int],
    n_design: Sequence[int],
) -> np.ndarray:
    """Per-item (m,n) scoring for empirical / S3 mixed designs."""
    s, h = state_to_sh(response_index, state_design)
    method = method.upper()
    P, N = s.shape
    if len(m_design) != N or len(n_design) != N:
        raise ValueError("m_design/n_design length must match N")
    if method in ("SU", "PM"):
        # these ignore m,n (aside from support of s,h)
        return build_score_matrix(response_index, state_design, method, int(m_design[0]), int(n_design[0]))
    out = np.zeros((P, N), dtype=np.int64)
    for i in range(N):
        mi, ni = int(m_design[i]), int(n_design[i])
        if method == "DI":
            out[:, i] = score_DI(s[:, i : i + 1], h[:, i : i + 1], mi).ravel()
        elif method == "RP":
            out[:, i] = score_RP(s[:, i : i + 1], h[:, i : i + 1], mi).ravel()
        elif method == "TF":
            out[:, i] = score_TF(s[:, i : i + 1], h[:, i : i + 1], mi, ni).ravel()
        else:
            raise ValueError(f"Unknown method={method}; use one of {GPCM_METHODS}")
    return out
