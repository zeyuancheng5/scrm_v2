"""Item-level model specification: design matrix + constraints."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class DesignBundle:
    """Cached per-item design at current quadrature nodes.

    eta[k, u] = offset[k, u] + sum_r X[k, u, r] * beta[r]
    """

    X: np.ndarray  # (K, S, R)
    offset: np.ndarray  # (K, S)


class ItemModelSpec(ABC):
    """One item's structural model inside the shared MML-EM-GH engine."""

    name: str
    m: int
    n: int
    states: Sequence[Tuple[int, int]]
    S: int
    n_params: int
    param_names: List[str]

    @abstractmethod
    def build_design(self, th0: np.ndarray, th1: np.ndarray) -> DesignBundle:
        """Build X and structural offset at GH nodes (th0=γ/φ, th1=θ)."""

    @abstractmethod
    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        ...

    @abstractmethod
    def constraints(self) -> List[Dict[str, Any]]:
        """SciPy SLSQP equality/inequality constraints on beta."""

    @abstractmethod
    def n_free(self) -> int:
        """Free parameter count for AIC/BIC (after identification)."""

    @abstractmethod
    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        ...

    def pack_scrm_like(self, beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Optional: split into (sparam, hparam) for SCRM comparison. Override if needed."""
        raise NotImplementedError(f"{self.name} has no SCRM-like pack")


def state_arrays(states: Sequence[Tuple[int, int]]) -> Tuple[np.ndarray, np.ndarray]:
    S = len(states)
    s_vals = np.fromiter((st[0] for st in states), dtype=np.int64, count=S)
    h_vals = np.fromiter((st[1] for st in states), dtype=np.int64, count=S)
    return s_vals, h_vals


def response_state_counts(S: int, response: np.ndarray) -> np.ndarray:
    counts = np.bincount(np.asarray(response, dtype=np.int64), minlength=S).astype(np.float64)
    return counts


def center_tau_from_counts(counts: np.ndarray, kickoff_point: float) -> np.ndarray:
    """Standardized log-ish kickoff used by SCRM gen_init (z-score of counts)."""
    std = counts.std(ddof=1)
    if std < 1e-12:
        tau = np.zeros_like(counts)
    else:
        tau = (counts - counts.mean()) / std
    tau = tau - tau.mean()
    return tau.astype(np.float64)


@dataclass
class SpecMeta:
    """Light metadata shared by concrete specs."""

    name: str
    m: int
    n: int
    states: Sequence[Tuple[int, int]]
    S: int = field(init=False)
    s_vals: np.ndarray = field(init=False, repr=False)
    h_vals: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.S = len(self.states)
        self.s_vals, self.h_vals = state_arrays(self.states)
