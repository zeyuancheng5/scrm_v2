"""
EM acceleration for SCRM-h / SCRM-r (optional switch).

- ``ramsay``: Ramsay (1975) linear extrapolation along the EM update direction.

Uses a log-likelihood safeguard: accept only if LL does not decrease.
"""
from __future__ import annotations

from typing import Callable, List, Sequence, Tuple

import numpy as np

AccelMode = str  # "none" | "ramsay"


def _copy_params(params: Sequence[np.ndarray]) -> List[np.ndarray]:
    return [np.asarray(p, dtype=np.float64).copy() for p in params]


def _params_add(
    base: Sequence[np.ndarray],
    delta: Sequence[np.ndarray],
    scale: float,
) -> List[np.ndarray]:
    return [
        np.asarray(b, dtype=np.float64) + float(scale) * np.asarray(d, dtype=np.float64)
        for b, d in zip(base, delta)
    ]


def _vec_norm(params: Sequence[np.ndarray]) -> float:
    return float(np.sqrt(sum(float(np.sum(p * p)) for p in params)))


def _clip_to_bounds(params: Sequence[np.ndarray], specs: Sequence) -> List[np.ndarray]:
    """Clip each item vector to spec box bounds (e.g. rho gaps >= 0)."""
    out: List[np.ndarray] = []
    for p, sp in zip(params, specs):
        b = np.asarray(p, dtype=np.float64).copy()
        bounds = sp.bounds()
        for i, (lo, hi) in enumerate(bounds):
            if lo is not None and hi is not None and lo == hi:
                b[i] = float(lo)
            else:
                if lo is not None:
                    b[i] = max(b[i], float(lo))
                if hi is not None:
                    b[i] = min(b[i], float(hi))
        out.append(b)
    return out


def _line_search(
    base: Sequence[np.ndarray],
    direction: Sequence[np.ndarray],
    ll_base: float,
    eval_ll: Callable[[Sequence[np.ndarray]], float],
    specs: Sequence,
    *,
    scales: Tuple[float, ...] = (1.0, 0.5, 0.25, 0.1),
    step_max: float = 2.0,
) -> Tuple[List[np.ndarray], float, float]:
    """Try scaled steps along direction; return best (params, ll, scale)."""
    best_p = _copy_params(base)
    best_ll = float(ll_base)
    best_s = 0.0
    for s in scales:
        s = float(min(max(s, 0.0), step_max))
        if s == 0.0:
            continue
        trial = _clip_to_bounds(_params_add(base, direction, s), specs)
        ll = float(eval_ll(trial))
        if np.isfinite(ll) and ll >= best_ll - 1e-10:
            if ll > best_ll + 1e-12:
                best_ll = ll
                best_p = trial
                best_s = s
    return best_p, best_ll, best_s


def ramsay_step(
    prev: Sequence[np.ndarray],
    curr: Sequence[np.ndarray],
    ll_curr: float,
    eval_ll: Callable[[Sequence[np.ndarray]], float],
    specs: Sequence,
) -> Tuple[List[np.ndarray], float, bool]:
    """
    Ramsay (1975): extrapolate along the last EM displacement.

        δ = θ_t − θ_{t−1},   θ* = θ_t + α δ

    α is chosen by a short line search (default tries 1, 0.5, 0.25).
    """
    delta = [c - p for c, p in zip(curr, prev)]
    if _vec_norm(delta) < 1e-14:
        return _copy_params(curr), float(ll_curr), False
    out, ll, scale = _line_search(
        curr, delta, ll_curr, eval_ll, specs, scales=(1.0, 0.5, 0.25, 0.1), step_max=2.0
    )
    return out, ll, bool(scale > 0.0)


def normalize_accel_mode(accelerate: str | None) -> str:
    if accelerate is None:
        return "none"
    key = str(accelerate).strip().lower()
    if key in ("", "none", "off", "false", "0"):
        return "none"
    if key in ("ramsay", "ram"):
        return "ramsay"
    raise ValueError(f"Unknown accelerate={accelerate!r}; use none or ramsay")
