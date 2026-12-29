"""Concrete (s,h) models: L0, L1=SCRM, SCRM-h=Add."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from estimators.scrm_h.spec import (
    DesignBundle,
    ItemModelSpec,
    SpecMeta,
    center_tau_from_counts,
    response_state_counts,
)


# ---------------------------------------------------------------------------
# L1: SCRM  η = τ_u + λ_s γ + ζ_h θ
# param order: [λ_1..λ_n, τ_1..τ_S, ζ_0..ζ_m]  (matches scrm M-step)
# ---------------------------------------------------------------------------
class SCRMSpec(ItemModelSpec):
    def __init__(
        self,
        m: int,
        n: int,
        states: Sequence[Tuple[int, int]],
        under_lambda_bound: Optional[float] = None,
        boundset: Tuple[Optional[float], Optional[float]] = (None, None),
    ):
        meta = SpecMeta(name="L1_SCRM", m=m, n=n, states=states)
        self.name = meta.name
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.under_lambda_bound = under_lambda_bound
        self.boundset = boundset
        self.n_params = n + self.S + (m + 1)
        self.param_names = (
            [f"lambda_s{s}" for s in range(1, n + 1)]
            + [f"tau_{s}-{h}" for s, h in self.states]
            + [f"zeta_h{h}" for h in range(m + 1)]
        )
        self._lam_slice = slice(0, n)
        self._tau_slice = slice(n, n + self.S)
        self._zeta_slice = slice(n + self.S, self.n_params)

    def build_design(self, th0: np.ndarray, th1: np.ndarray) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        idx = np.arange(self.S)
        # λ_s * γ : column s-1 gets th0 when state.s == s
        for j in range(self.S):
            X[:, j, self.s_vals[j] - 1] = th0
        # τ_u
        X[:, idx, self._tau_slice.start + idx] = 1.0
        # ζ_h * θ
        for j in range(self.S):
            X[:, j, self._zeta_slice.start + self.h_vals[j]] = th1
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        us = -self.m if self.under_lambda_bound is None else self.under_lambda_bound
        m, n, S = self.m, self.n, self.S
        return (
            [(us, us)]
            + [(None, 0.0)] * (m - 2)
            + [(0.0, 0.0)]
            + [(0.0, None)] * (n - m)
            + [self.boundset] * S
            + [(None, 0.0)]
            + [(None, None)] * (m - 1)
            + [(0.0, None)]
        )

    def constraints(self) -> List[Dict[str, Any]]:
        n, S, m = self.n, self.S, self.m
        c_tau = np.zeros(self.n_params)
        c_tau[n : n + S] = 1.0
        c_zeta = np.zeros(self.n_params)
        c_zeta[n + S :] = 1.0
        return [
            {"type": "eq", "fun": lambda p, c=c_tau: float(c @ p), "jac": lambda p, c=c_tau: c},
            {"type": "eq", "fun": lambda p, c=c_zeta: float(c @ p), "jac": lambda p, c=c_zeta: c},
        ]

    def n_free(self) -> int:
        # match scrm AIC: |sparam|-2 + |hparam|-1  (λ two hard fixes; sum ζ = 0)
        return (self.n + self.S - 2) + (self.m + 1 - 1)

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        """Match scrm.gen_init (bounds applied on first M-step)."""
        counts = response_state_counts(self.S, response)
        std = counts.std(ddof=1)
        tau = (counts - counts.mean()) / std if std > 1e-12 else np.zeros(self.S)
        lam = np.zeros(self.n, dtype=np.float64)
        lam[self.m - 1] = kickoff_point
        zeta = np.zeros(self.m + 1, dtype=np.float64)
        zeta[0] = -kickoff_point
        zeta[-1] = kickoff_point
        return np.concatenate([lam, tau.astype(np.float64), zeta])

    def pack_scrm_like(self, beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return beta[self._lam_slice.start : self._tau_slice.stop].copy(), beta[self._zeta_slice].copy()


# ---------------------------------------------------------------------------
# L0: η = τ_u + a (2h−s) θ + s γ
# params: [a, τ_1..τ_S]; γ channel is structural offset
# ---------------------------------------------------------------------------
class L0Spec(ItemModelSpec):
    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name="L0", m=m, n=n, states=states)
        self.name = meta.name
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.r_vals = (2 * self.h_vals - self.s_vals).astype(np.float64)
        self.n_params = 1 + self.S
        self.param_names = ["a"] + [f"tau_{s}-{h}" for s, h in self.states]

    def build_design(self, th0: np.ndarray, th1: np.ndarray) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        # a * (2h-s) * θ
        X[:, :, 0] = th1[:, None] * self.r_vals[None, :]
        # τ
        idx = np.arange(self.S)
        X[:, idx, 1 + idx] = 1.0
        # s * γ structural
        offset = th0[:, None] * self.s_vals[None, :].astype(np.float64)
        return DesignBundle(X=X, offset=offset)

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        return [(None, None)] * self.n_params

    def constraints(self) -> List[Dict[str, Any]]:
        c = np.zeros(self.n_params)
        c[1:] = 1.0
        return [{"type": "eq", "fun": lambda p, c=c: float(c @ p), "jac": lambda p, c=c: c}]

    def n_free(self) -> int:
        return 1 + (self.S - 1)

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        counts = response_state_counts(self.S, response)
        tau = center_tau_from_counts(counts, kickoff_point)
        return np.concatenate([[kickoff_point], tau])


# ---------------------------------------------------------------------------
# L0δ: η = τ_u + [a(2h−s) + δ_u] θ + s γ   (comp M2 spirit)
# params: [a, τ_1..τ_S, δ_1..δ_S]; sum τ = 0, sum δ = 0
# ---------------------------------------------------------------------------
class L0DeltaSpec(ItemModelSpec):
    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name="L0delta", m=m, n=n, states=states)
        self.name = meta.name
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.r_vals = (2 * self.h_vals - self.s_vals).astype(np.float64)
        self.n_params = 1 + 2 * self.S
        self._tau_slice = slice(1, 1 + self.S)
        self._delta_slice = slice(1 + self.S, 1 + 2 * self.S)
        self.param_names = (
            ["a"]
            + [f"tau_{s}-{h}" for s, h in self.states]
            + [f"delta_{s}-{h}" for s, h in self.states]
        )

    def build_design(self, th0: np.ndarray, th1: np.ndarray) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        idx = np.arange(self.S)
        # a * (2h-s) * θ
        X[:, :, 0] = th1[:, None] * self.r_vals[None, :]
        # τ_u
        X[:, idx, self._tau_slice.start + idx] = 1.0
        # δ_u * θ
        X[:, idx, self._delta_slice.start + idx] = th1[:, None]
        offset = th0[:, None] * self.s_vals[None, :].astype(np.float64)
        return DesignBundle(X=X, offset=offset)

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        return [(None, None)] * self.n_params

    def constraints(self) -> List[Dict[str, Any]]:
        c_tau = np.zeros(self.n_params)
        c_tau[self._tau_slice] = 1.0
        c_delta = np.zeros(self.n_params)
        c_delta[self._delta_slice] = 1.0
        return [
            {"type": "eq", "fun": lambda p, c=c_tau: float(c @ p), "jac": lambda p, c=c_tau: c},
            {"type": "eq", "fun": lambda p, c=c_delta: float(c @ p), "jac": lambda p, c=c_delta: c},
        ]

    def n_free(self) -> int:
        return 1 + (self.S - 1) + (self.S - 1)

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        counts = response_state_counts(self.S, response)
        tau = center_tau_from_counts(counts, kickoff_point)
        delta = np.zeros(self.S, dtype=np.float64)
        return np.concatenate([[kickoff_point], tau, delta])


# ---------------------------------------------------------------------------
# M1 (comp 0716 update): η = τ_u + a(2h−s)θ + d·s·γ
# item-level d scales the γ·s channel; d≡1 → M0/L0
# params: [a, d, τ_1..τ_S]; sum τ = 0
# ---------------------------------------------------------------------------
class CompM1Spec(ItemModelSpec):
    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name="M1", m=m, n=n, states=states)
        self.name = meta.name
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.r_vals = (2 * self.h_vals - self.s_vals).astype(np.float64)
        self.n_params = 2 + self.S
        self._tau_slice = slice(2, 2 + self.S)
        self.param_names = ["a", "d"] + [f"tau_{s}-{h}" for s, h in self.states]

    def build_design(self, th0: np.ndarray, th1: np.ndarray) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        idx = np.arange(self.S)
        s = self.s_vals.astype(np.float64)
        X[:, :, 0] = th1[:, None] * self.r_vals[None, :]          # a(2h-s)θ
        X[:, :, 1] = th0[:, None] * s[None, :]                     # d·s·γ
        X[:, idx, self._tau_slice.start + idx] = 1.0
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        return [(None, None)] * self.n_params

    def constraints(self) -> List[Dict[str, Any]]:
        c = np.zeros(self.n_params)
        c[self._tau_slice] = 1.0
        return [{"type": "eq", "fun": lambda p, c=c: float(c @ p), "jac": lambda p, c=c: c}]

    def n_free(self) -> int:
        return 2 + (self.S - 1)

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        counts = response_state_counts(self.S, response)
        tau = center_tau_from_counts(counts, kickoff_point)
        return np.concatenate([[kickoff_point, 1.0], tau])


# ---------------------------------------------------------------------------
# M2 (comp 0716 update): η = τ_u + [a(2h−s)+δ_u]θ + d_u·s·γ
# params: [a, τ_1..τ_S, δ_1..δ_S, d_1..d_S]; sum τ = sum δ = 0
# ---------------------------------------------------------------------------
class CompM2Spec(ItemModelSpec):
    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name="M2", m=m, n=n, states=states)
        self.name = meta.name
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.r_vals = (2 * self.h_vals - self.s_vals).astype(np.float64)
        self.n_params = 1 + 3 * self.S
        self._tau_slice = slice(1, 1 + self.S)
        self._delta_slice = slice(1 + self.S, 1 + 2 * self.S)
        self._d_slice = slice(1 + 2 * self.S, 1 + 3 * self.S)
        self.param_names = (
            ["a"]
            + [f"tau_{s}-{h}" for s, h in self.states]
            + [f"delta_{s}-{h}" for s, h in self.states]
            + [f"d_{s}-{h}" for s, h in self.states]
        )

    def build_design(self, th0: np.ndarray, th1: np.ndarray) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        idx = np.arange(self.S)
        s = self.s_vals.astype(np.float64)
        X[:, :, 0] = th1[:, None] * self.r_vals[None, :]
        X[:, idx, self._tau_slice.start + idx] = 1.0
        X[:, idx, self._delta_slice.start + idx] = th1[:, None]
        # d_u * s * γ  (column for state u only)
        X[:, idx, self._d_slice.start + idx] = th0[:, None] * s[None, :]
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        return [(None, None)] * self.n_params

    def constraints(self) -> List[Dict[str, Any]]:
        c_tau = np.zeros(self.n_params)
        c_tau[self._tau_slice] = 1.0
        c_delta = np.zeros(self.n_params)
        c_delta[self._delta_slice] = 1.0
        return [
            {"type": "eq", "fun": lambda p, c=c_tau: float(c @ p), "jac": lambda p, c=c_tau: c},
            {"type": "eq", "fun": lambda p, c=c_delta: float(c @ p), "jac": lambda p, c=c_delta: c},
        ]

    def n_free(self) -> int:
        # a + (S-1) τ + (S-1) δ + S d
        return 1 + (self.S - 1) + (self.S - 1) + self.S

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        counts = response_state_counts(self.S, response)
        tau = center_tau_from_counts(counts, kickoff_point)
        delta = np.zeros(self.S, dtype=np.float64)
        d = np.ones(self.S, dtype=np.float64)
        return np.concatenate([[kickoff_point], tau, delta, d])


# ---------------------------------------------------------------------------
# SCRM_h: SCRM-Add  η = b_u + A_s γ + C_h θ
# params: [b_1..b_S, a_0..a_{n-1}, c_0..c_m] with a0=c0 fixed 0
# ---------------------------------------------------------------------------
class AddSpec(ItemModelSpec):
    def __init__(
        self,
        m: int,
        n: int,
        states: Sequence[Tuple[int, int]],
        use_interaction: bool = False,
        c_nonneg: bool = False,
    ):
        meta = SpecMeta(name="SCRM-h_Add" if not use_interaction else "L3_AddInteract", m=m, n=n, states=states)
        self.name = meta.name
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.use_interaction = use_interaction
        # c_nonneg: free gaps c_1..c_m ≥ 0 ⇒ C_h = Σ_{ℓ≤h} c_ℓ nondecreasing in h
        # (parallel to SCRM_r's ρ≥0 ⇒ R_r nondecreasing). Anchors a0=c0 stay 0.
        self.c_nonneg = bool(c_nonneg)
        self.n_b, self.n_a, self.n_c = self.S, n, m + 1
        self.n_d = self.S if use_interaction else 0
        self.n_params = self.n_b + self.n_a + self.n_c + self.n_d
        self.b_slice = slice(0, self.n_b)
        self.a_slice = slice(self.n_b, self.n_b + self.n_a)
        self.c_slice = slice(self.n_b + self.n_a, self.n_b + self.n_a + self.n_c)
        self.d_slice = (
            slice(self.n_b + self.n_a + self.n_c, self.n_params) if use_interaction else None
        )
        self.param_names = (
            [f"b_{s}-{h}" for s, h in self.states]
            + [f"a{r}" for r in range(n)]
            + [f"c{r}" for r in range(m + 1)]
            + ([f"d_{s}-{h}" for s, h in self.states] if use_interaction else [])
        )
        # cumulative masks (same as scrm_add)
        self.a_mask = np.zeros((self.S, n), dtype=np.float64)
        self.c_mask = np.zeros((self.S, m + 1), dtype=np.float64)
        for j in range(self.S):
            s, h = int(self.s_vals[j]), int(self.h_vals[j])
            if s > 0:
                self.a_mask[j, :s] = 1.0
            self.c_mask[j, : h + 1] = 1.0

    def build_design(self, th0: np.ndarray, th1: np.ndarray) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        idx = np.arange(self.S)
        X[:, idx, self.b_slice.start + idx] = 1.0
        X[:, :, self.a_slice] = th0[:, None, None] * self.a_mask[None, :, :]
        X[:, :, self.c_slice] = th1[:, None, None] * self.c_mask[None, :, :]
        if self.use_interaction and self.d_slice is not None:
            pt = (th0 * th1)[:, None]
            X[:, idx, self.d_slice.start + idx] = pt
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        b = [(None, None)] * self.n_params
        # a0, c0 fixed at 0
        b[self.a_slice.start] = (0.0, 0.0)
        b[self.c_slice.start] = (0.0, 0.0)
        if self.c_nonneg:
            for i in range(self.c_slice.start + 1, self.c_slice.stop):
                b[i] = (0.0, None)
        return b

    def constraints(self) -> List[Dict[str, Any]]:
        cons = []
        c_b = np.zeros(self.n_params)
        c_b[self.b_slice] = 1.0
        cons.append({"type": "eq", "fun": lambda p, c=c_b: float(c @ p), "jac": lambda p, c=c_b: c})
        if self.use_interaction and self.d_slice is not None:
            c_d = np.zeros(self.n_params)
            c_d[self.d_slice] = 1.0
            cons.append({"type": "eq", "fun": lambda p, c=c_d: float(c @ p), "jac": lambda p, c=c_d: c})
        return cons

    def n_free(self) -> int:
        free = (self.S - 1) + (self.n - 1) + self.m
        if self.use_interaction:
            free += self.S - 1
        return free

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        counts = response_state_counts(self.S, response)
        std = max(float(counts.std(ddof=1)), 1.0)
        b = ((counts - counts.mean()) / std) * kickoff_point
        b = b - b.mean()
        beta = np.zeros(self.n_params, dtype=np.float64)
        beta[self.b_slice] = b
        return beta


# ---------------------------------------------------------------------------
# SCRM-r / L3r / SCRM-r-int: Add on s-ladder (γ) and r=2h−s ladder (θ)
#   SCRM-r:      η = b_u + A_s γ + R_r θ
#   L3r:      η = b_u + A_s γ + R_r θ + d_u θ γ          (free state interact)
#   SCRM-r-int:  η = b_u + A_s γ + R_r θ + ω A_s R_r θ γ    (+1 structured interact)
# gaps a_ℓ on s; gaps ρ on r levels.  (ω form uses θγ so not absorbed into b.)
# ---------------------------------------------------------------------------
class AddRSpec(ItemModelSpec):
    def __init__(
        self,
        m: int,
        n: int,
        states: Sequence[Tuple[int, int]],
        interaction: Optional[str] = None,
    ):
        """
        interaction:
          None / 'none' — SCRM-r
          'du' / 'free' — L3r with d_u θγ
          'omega' / 'int' — SCRM-r-int with ω A_s R_r θγ
        """
        mode = (interaction or "none").strip().lower()
        if mode in ("none", "", "scrm_r"):
            mode = "none"
        elif mode in ("du", "free", "l3r", "d"):
            mode = "du"
        elif mode in ("omega", "int", "scrm_r-int", "scrm_rint", "w"):
            mode = "omega"
        else:
            raise ValueError(f"Unknown AddR interaction={interaction!r}")

        name = {"none": "SCRM-r", "du": "L3r", "omega": "SCRM-r_int"}[mode]
        meta = SpecMeta(name=name, m=m, n=n, states=states)
        self.name = meta.name
        self.interaction = mode
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.r_vals = (2 * self.h_vals - self.s_vals).astype(np.int64)
        self.r_levels = np.unique(self.r_vals)  # sorted ascending
        self.M_r = int(self.r_levels.shape[0])
        self.r_index = np.searchsorted(self.r_levels, self.r_vals).astype(np.int64)

        self.n_b, self.n_a, self.n_rho = self.S, n, self.M_r
        self.n_d = self.S if mode == "du" else 0
        self.n_omega = 1 if mode == "omega" else 0
        self.n_params = self.n_b + self.n_a + self.n_rho + self.n_d + self.n_omega
        self.b_slice = slice(0, self.n_b)
        self.a_slice = slice(self.n_b, self.n_b + self.n_a)
        self.rho_slice = slice(self.n_b + self.n_a, self.n_b + self.n_a + self.n_rho)
        base = self.n_b + self.n_a + self.n_rho
        self.d_slice = slice(base, base + self.n_d) if self.n_d else None
        self.omega_slice = slice(base + self.n_d, self.n_params) if self.n_omega else None
        self.param_names = (
            [f"b_{s}-{h}" for s, h in self.states]
            + [f"a{r}" for r in range(n)]
            + [f"rho_r{int(rv)}" for rv in self.r_levels]
            + ([f"d_{s}-{h}" for s, h in self.states] if mode == "du" else [])
            + (["omega"] if mode == "omega" else [])
        )
        # Nonlinear in β when ω couples to A(a), R(ρ)
        self.design_depends_on_beta = mode == "omega"

        self.a_mask = np.zeros((self.S, n), dtype=np.float64)
        for j in range(self.S):
            s = int(self.s_vals[j])
            if s > 0:
                self.a_mask[j, :s] = 1.0

        self.rho_mask = np.zeros((self.S, self.M_r), dtype=np.float64)
        for j in range(self.S):
            k = int(self.r_index[j])
            self.rho_mask[j, : k + 1] = 1.0

    def _channel_AR(self, beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        A = self.a_mask @ beta[self.a_slice]
        R = self.rho_mask @ beta[self.rho_slice]
        return A, R

    def build_design(
        self,
        th0: np.ndarray,
        th1: np.ndarray,
        beta: Optional[np.ndarray] = None,
    ) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        idx = np.arange(self.S)
        X[:, idx, self.b_slice.start + idx] = 1.0
        X[:, :, self.a_slice] = th0[:, None, None] * self.a_mask[None, :, :]
        X[:, :, self.rho_slice] = th1[:, None, None] * self.rho_mask[None, :, :]
        pt = (th0 * th1)[:, None]
        if self.interaction == "du" and self.d_slice is not None:
            X[:, idx, self.d_slice.start + idx] = pt
        if self.interaction == "omega" and self.omega_slice is not None:
            # Freeze A,R from provided beta (or 0); M-step rebuilds each eval for exact Q.
            if beta is None:
                A = np.zeros(self.S, dtype=np.float64)
                R = np.zeros(self.S, dtype=np.float64)
            else:
                A, R = self._channel_AR(np.asarray(beta, dtype=np.float64))
            X[:, :, self.omega_slice.start] = pt * (A * R)[None, :]
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def eta_and_jac(
        self, th0: np.ndarray, th1: np.ndarray, beta: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """η(K,S) and ∂η/∂β (K,S,R) for omega interaction (exact)."""
        beta = np.asarray(beta, dtype=np.float64)
        K = th0.shape[0]
        A, R = self._channel_AR(beta)
        omega = float(beta[self.omega_slice.start]) if self.omega_slice is not None else 0.0
        b = beta[self.b_slice]
        eta = b[None, :] + th0[:, None] * A[None, :] + th1[:, None] * R[None, :]
        eta = eta + omega * (th0 * th1)[:, None] * (A * R)[None, :]
        jac = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        idx = np.arange(self.S)
        jac[:, idx, self.b_slice.start + idx] = 1.0
        # ∂η/∂a = γ M^a + ω θγ R M^a
        coef_a = th0[:, None] + omega * (th0 * th1)[:, None] * R[None, :]
        jac[:, :, self.a_slice] = coef_a[:, :, None] * self.a_mask[None, :, :]
        # ∂η/∂ρ = θ M^ρ + ω θγ A M^ρ
        coef_r = th1[:, None] + omega * (th0 * th1)[:, None] * A[None, :]
        jac[:, :, self.rho_slice] = coef_r[:, :, None] * self.rho_mask[None, :, :]
        if self.omega_slice is not None:
            jac[:, :, self.omega_slice.start] = (th0 * th1)[:, None] * (A * R)[None, :]
        return np.clip(eta, -75.0, 75.0), jac

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        b = [(None, None)] * self.n_params
        b[self.a_slice.start] = (0.0, 0.0)          # a0
        b[self.rho_slice.start] = (0.0, 0.0)        # rho at min r
        return b

    def constraints(self) -> List[Dict[str, Any]]:
        cons = []
        c_b = np.zeros(self.n_params)
        c_b[self.b_slice] = 1.0
        cons.append({"type": "eq", "fun": lambda p, c=c_b: float(c @ p), "jac": lambda p, c=c_b: c})
        if self.interaction == "du" and self.d_slice is not None:
            c_d = np.zeros(self.n_params)
            c_d[self.d_slice] = 1.0
            cons.append({"type": "eq", "fun": lambda p, c=c_d: float(c @ p), "jac": lambda p, c=c_d: c})
        return cons

    def n_free(self) -> int:
        free = (self.S - 1) + (self.n - 1) + (self.M_r - 1)
        if self.interaction == "du":
            free += self.S - 1
        elif self.interaction == "omega":
            free += 1
        return free

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        counts = response_state_counts(self.S, response)
        std = max(float(counts.std(ddof=1)), 1.0)
        b = ((counts - counts.mean()) / std) * kickoff_point
        b = b - b.mean()
        beta = np.zeros(self.n_params, dtype=np.float64)
        beta[self.b_slice] = b
        return beta

    def channel_curves(self, beta: np.ndarray) -> Dict[str, np.ndarray]:
        """Return A(s) on 1..n and R(r) on r_levels for interpretation."""
        a = beta[self.a_slice]
        rho = beta[self.rho_slice]
        A_by_s = np.zeros(self.n + 1, dtype=np.float64)
        A_by_s[1:] = np.cumsum(a)
        R_by_level = np.cumsum(rho)
        out = {
            "s_grid": np.arange(1, self.n + 1),
            "A_s": A_by_s[1:],
            "r_levels": self.r_levels.copy(),
            "R_r": R_by_level,
            "a_gaps": a.copy(),
            "rho_gaps": rho.copy(),
        }
        if self.interaction == "omega" and self.omega_slice is not None:
            out["omega"] = np.array([beta[self.omega_slice.start]])
        return out


# ---------------------------------------------------------------------------
# SCRM-r-testlet: one shared ξ per testlet (section), state-dependent loading
#   η = b_u + A_s γ + R_r θ + λ_i f(u) ξ
#   f(u)=s by default (volume residual); ξ⊥(γ,θ), Var(ξ)=1.
# ---------------------------------------------------------------------------
class AddRTestletSpec(ItemModelSpec):
    """SCRM-r + testlet factor λ_i·f(u)·ξ (requires 3D GH; pass th2=ξ nodes)."""

    def __init__(
        self,
        m: int,
        n: int,
        states: Sequence[Tuple[int, int]],
        f_mode: str = "s",
        common_lambda: bool = False,
    ):
        mode = (f_mode or "s").strip().lower().replace("*", "").replace("×", "")
        if mode in ("sxh", "s_h", "product"):
            mode = "sh"
        if mode not in ("s", "r", "a", "sh"):
            raise ValueError(f"Unknown testlet f_mode={f_mode!r}; use 's','r','a','sh'")
        meta = SpecMeta(name="SCRM-r_testlet", m=m, n=n, states=states)
        self.name = meta.name
        self.f_mode = mode
        self.common_lambda = bool(common_lambda)
        self.uses_testlet = True
        self.design_depends_on_beta = False
        self.interaction = "none"
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.r_vals = (2 * self.h_vals - self.s_vals).astype(np.int64)
        self.r_levels = np.unique(self.r_vals)
        self.M_r = int(self.r_levels.shape[0])
        self.r_index = np.searchsorted(self.r_levels, self.r_vals).astype(np.int64)

        self.n_b, self.n_a, self.n_rho = self.S, n, self.M_r
        self.n_lam = 1
        self.n_params = self.n_b + self.n_a + self.n_rho + self.n_lam
        self.b_slice = slice(0, self.n_b)
        self.a_slice = slice(self.n_b, self.n_b + self.n_a)
        self.rho_slice = slice(self.n_b + self.n_a, self.n_b + self.n_a + self.n_rho)
        self.lam_slice = slice(self.n_b + self.n_a + self.n_rho, self.n_params)
        self.d_slice = None
        self.omega_slice = None
        self.param_names = (
            [f"b_{s}-{h}" for s, h in self.states]
            + [f"a{r}" for r in range(n)]
            + [f"rho_r{int(rv)}" for rv in self.r_levels]
            + ["lambda_t"]
        )

        self.a_mask = np.zeros((self.S, n), dtype=np.float64)
        for j in range(self.S):
            s = int(self.s_vals[j])
            if s > 0:
                self.a_mask[j, :s] = 1.0
        self.rho_mask = np.zeros((self.S, self.M_r), dtype=np.float64)
        for j in range(self.S):
            k = int(self.r_index[j])
            self.rho_mask[j, : k + 1] = 1.0

        # f(u) loading profile (fixed contrast; scaled by λ_i · ξ)
        if mode == "s":
            self.f_u = self.s_vals.astype(np.float64)
        elif mode == "r":
            self.f_u = self.r_vals.astype(np.float64)
        elif mode == "sh":
            # centered s·h so ∑_u f(u)=0 within item (no level shift)
            sh = self.s_vals.astype(np.float64) * self.h_vals.astype(np.float64)
            self.f_u = sh - float(sh.mean())
        else:  # 'a' — use unit steps on s-ladder (like A with a≡1)
            self.f_u = self.a_mask.sum(axis=1)

    def build_design(
        self,
        th0: np.ndarray,
        th1: np.ndarray,
        beta: Optional[np.ndarray] = None,
        th2: Optional[np.ndarray] = None,
    ) -> DesignBundle:
        if th2 is None:
            raise ValueError("AddRTestletSpec.build_design requires th2 (ξ nodes)")
        K = th0.shape[0]
        if th2.shape[0] != K:
            raise ValueError(f"th2 length {th2.shape[0]} != th0 length {K}")
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        idx = np.arange(self.S)
        X[:, idx, self.b_slice.start + idx] = 1.0
        X[:, :, self.a_slice] = th0[:, None, None] * self.a_mask[None, :, :]
        X[:, :, self.rho_slice] = th1[:, None, None] * self.rho_mask[None, :, :]
        X[:, :, self.lam_slice.start] = th2[:, None] * self.f_u[None, :]
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        b = [(None, None)] * self.n_params
        b[self.a_slice.start] = (0.0, 0.0)
        b[self.rho_slice.start] = (0.0, 0.0)
        return b

    def constraints(self) -> List[Dict[str, Any]]:
        c_b = np.zeros(self.n_params)
        c_b[self.b_slice] = 1.0
        return [{"type": "eq", "fun": lambda p, c=c_b: float(c @ p), "jac": lambda p, c=c_b: c}]

    def n_free(self) -> int:
        # free λ unless common_lambda (then λ counted once at fit level — still 1 here;
        # common_lambda enforced by sharing params externally; per-item still 1 free if not tied)
        return (self.S - 1) + (self.n - 1) + (self.M_r - 1) + 1

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        counts = response_state_counts(self.S, response)
        std = max(float(counts.std(ddof=1)), 1.0)
        b = ((counts - counts.mean()) / std) * kickoff_point
        b = b - b.mean()
        beta = np.zeros(self.n_params, dtype=np.float64)
        beta[self.b_slice] = b
        beta[self.lam_slice.start] = 0.3 * kickoff_point / max(kickoff_point, 1e-8) * 0.3
        # small positive loading
        beta[self.lam_slice.start] = 0.2
        return beta

    def channel_curves(self, beta: np.ndarray) -> Dict[str, np.ndarray]:
        a = beta[self.a_slice]
        rho = beta[self.rho_slice]
        A_by_s = np.zeros(self.n + 1, dtype=np.float64)
        A_by_s[1:] = np.cumsum(a)
        return {
            "s_grid": np.arange(1, self.n + 1),
            "A_s": A_by_s[1:],
            "r_levels": self.r_levels.copy(),
            "R_r": np.cumsum(rho),
            "a_gaps": a.copy(),
            "rho_gaps": rho.copy(),
            "lambda_t": np.array([beta[self.lam_slice.start]]),
            "f_mode": np.array([{"s": 0, "r": 1, "a": 2, "sh": 3}[self.f_mode]]),
        }


# ---------------------------------------------------------------------------
# SCRM-r-cumB / SCRM-r-sr: intercepts use the SAME cumulative design as A,R
#   B_s = Σ_{ℓ≤s} g_ℓ ,  D_r = Σ_{k≤r} δ_k   (g0=δ_{rmin}=0)
#   η = B_s + D_r + A_s γ + R_r θ
# Equivalent to additive α_s+β_r on (s,r); coded with a_mask / rho_mask.
# ---------------------------------------------------------------------------
class AddRStructBSpec(ItemModelSpec):
    """SCRM-r with cumulative intercepts B_s + D_r (parallel to A_s, R_r)."""

    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name="SCRM-r_cumB", m=m, n=n, states=states)
        self.name = meta.name
        self.interaction = "none"
        self.design_depends_on_beta = False
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.r_vals = (2 * self.h_vals - self.s_vals).astype(np.int64)
        self.r_levels = np.unique(self.r_vals)
        self.M_r = int(self.r_levels.shape[0])
        self.r_index = np.searchsorted(self.r_levels, self.r_vals).astype(np.int64)

        # gaps: g (→B_s), δ (→D_r), a (→A_s), ρ (→R_r)
        self.n_g = self.n_a = n
        self.n_delta = self.n_rho = self.M_r
        self.n_params = self.n_g + self.n_delta + self.n_a + self.n_rho
        self.g_slice = slice(0, self.n_g)
        self.delta_slice = slice(self.n_g, self.n_g + self.n_delta)
        self.a_slice = slice(self.n_g + self.n_delta, self.n_g + self.n_delta + self.n_a)
        self.rho_slice = slice(self.n_g + self.n_delta + self.n_a, self.n_params)
        self.b_slice = None
        self.d_slice = None
        self.omega_slice = None
        self.alpha_slice = None  # not used (avoid freemap sum-zero)
        self.beta_r_slice = None
        self.param_names = (
            [f"g{r}" for r in range(n)]
            + [f"delta_r{int(rv)}" for rv in self.r_levels]
            + [f"a{r}" for r in range(n)]
            + [f"rho_r{int(rv)}" for rv in self.r_levels]
        )

        self.a_mask = np.zeros((self.S, n), dtype=np.float64)
        for j in range(self.S):
            s = int(self.s_vals[j])
            if s > 0:
                self.a_mask[j, :s] = 1.0
        self.rho_mask = np.zeros((self.S, self.M_r), dtype=np.float64)
        for j in range(self.S):
            k = int(self.r_index[j])
            self.rho_mask[j, : k + 1] = 1.0

    def build_design(
        self,
        th0: np.ndarray,
        th1: np.ndarray,
        beta: Optional[np.ndarray] = None,
    ) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        # intercept: same cumulative masks as A,R (no latent multiplier)
        X[:, :, self.g_slice] = self.a_mask[None, :, :]
        X[:, :, self.delta_slice] = self.rho_mask[None, :, :]
        X[:, :, self.a_slice] = th0[:, None, None] * self.a_mask[None, :, :]
        X[:, :, self.rho_slice] = th1[:, None, None] * self.rho_mask[None, :, :]
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        b = [(None, None)] * self.n_params
        # same anchors as A/R: first gap on each ladder fixed at 0
        b[self.g_slice.start] = (0.0, 0.0)
        b[self.delta_slice.start] = (0.0, 0.0)
        b[self.a_slice.start] = (0.0, 0.0)
        b[self.rho_slice.start] = (0.0, 0.0)
        return b

    def constraints(self) -> List[Dict[str, Any]]:
        return []

    def n_free(self) -> int:
        return (self.n - 1) + (self.M_r - 1) + (self.n - 1) + (self.M_r - 1)

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        out = np.zeros(self.n_params, dtype=np.float64)
        out[self.g_slice] = kickoff_point
        out[self.g_slice.start] = 0.0
        out[self.delta_slice] = kickoff_point
        out[self.delta_slice.start] = 0.0
        out[self.a_slice] = kickoff_point
        out[self.a_slice.start] = 0.0
        out[self.rho_slice] = kickoff_point
        out[self.rho_slice.start] = 0.0
        return out

    def implied_b(self, beta: np.ndarray) -> np.ndarray:
        """B_s + D_r from cumulative gaps."""
        beta = np.asarray(beta, dtype=np.float64)
        return self.a_mask @ beta[self.g_slice] + self.rho_mask @ beta[self.delta_slice]

    def channel_curves(self, beta: np.ndarray) -> Dict[str, np.ndarray]:
        g = beta[self.g_slice]
        delta = beta[self.delta_slice]
        a = beta[self.a_slice]
        rho = beta[self.rho_slice]
        B_by_s = np.zeros(self.n + 1, dtype=np.float64)
        B_by_s[1:] = np.cumsum(g)
        A_by_s = np.zeros(self.n + 1, dtype=np.float64)
        A_by_s[1:] = np.cumsum(a)
        return {
            "s_grid": np.arange(1, self.n + 1),
            "B_s": B_by_s[1:],
            "D_r": np.cumsum(delta),
            "A_s": A_by_s[1:],
            "R_r": np.cumsum(rho),
            "r_levels": self.r_levels.copy(),
            "g_gaps": g.copy(),
            "delta_gaps": delta.copy(),
            "a_gaps": a.copy(),
            "rho_gaps": rho.copy(),
        }


# ---------------------------------------------------------------------------
# SCRM-r-cumB-int: cumulative intercepts + item product
#   η = B_s + D_r + c_i B_s D_r + A_s γ + R_r θ
# Nonlinear in (g,δ,c) → eta_and_jac.
# ---------------------------------------------------------------------------
class AddRCumBProdSpec(ItemModelSpec):
    """SCRM-r_cumB plus c·B·D intercept interaction."""

    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name="SCRM-r_cumB_int", m=m, n=n, states=states)
        self.name = meta.name
        self.interaction = "prod"
        self.design_depends_on_beta = True
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.r_vals = (2 * self.h_vals - self.s_vals).astype(np.int64)
        self.r_levels = np.unique(self.r_vals)
        self.M_r = int(self.r_levels.shape[0])
        self.r_index = np.searchsorted(self.r_levels, self.r_vals).astype(np.int64)

        self.n_g = self.n_a = n
        self.n_delta = self.n_rho = self.M_r
        self.n_params = self.n_g + self.n_delta + 1 + self.n_a + self.n_rho
        self.g_slice = slice(0, self.n_g)
        self.delta_slice = slice(self.n_g, self.n_g + self.n_delta)
        self.c_slice = slice(self.n_g + self.n_delta, self.n_g + self.n_delta + 1)
        base = self.n_g + self.n_delta + 1
        self.a_slice = slice(base, base + self.n_a)
        self.rho_slice = slice(base + self.n_a, self.n_params)
        self.b_slice = None
        self.d_slice = None
        self.omega_slice = None
        self.param_names = (
            [f"g{r}" for r in range(n)]
            + [f"delta_r{int(rv)}" for rv in self.r_levels]
            + ["c_BD"]
            + [f"a{r}" for r in range(n)]
            + [f"rho_r{int(rv)}" for rv in self.r_levels]
        )

        self.a_mask = np.zeros((self.S, n), dtype=np.float64)
        for j in range(self.S):
            s = int(self.s_vals[j])
            if s > 0:
                self.a_mask[j, :s] = 1.0
        self.rho_mask = np.zeros((self.S, self.M_r), dtype=np.float64)
        for j in range(self.S):
            k = int(self.r_index[j])
            self.rho_mask[j, : k + 1] = 1.0

    def _BD(self, beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        B = self.a_mask @ beta[self.g_slice]
        D = self.rho_mask @ beta[self.delta_slice]
        return B, D

    def build_design(
        self,
        th0: np.ndarray,
        th1: np.ndarray,
        beta: Optional[np.ndarray] = None,
    ) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        if beta is None:
            B = np.zeros(self.S)
            D = np.zeros(self.S)
            c = 0.0
        else:
            beta = np.asarray(beta, dtype=np.float64)
            B, D = self._BD(beta)
            c = float(beta[self.c_slice.start])
        # linearized: ∂η/∂g=(1+cD)M^g, ∂η/∂δ=(1+cB)M^δ, ∂η/∂c=BD
        X[:, :, self.g_slice] = (1.0 + c * D)[None, :, None] * self.a_mask[None, :, :]
        X[:, :, self.delta_slice] = (1.0 + c * B)[None, :, None] * self.rho_mask[None, :, :]
        X[:, :, self.c_slice.start] = (B * D)[None, :]
        X[:, :, self.a_slice] = th0[:, None, None] * self.a_mask[None, :, :]
        X[:, :, self.rho_slice] = th1[:, None, None] * self.rho_mask[None, :, :]
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def eta_and_jac(
        self, th0: np.ndarray, th1: np.ndarray, beta: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        beta = np.asarray(beta, dtype=np.float64)
        K = th0.shape[0]
        B, D = self._BD(beta)
        c = float(beta[self.c_slice.start])
        A = self.a_mask @ beta[self.a_slice]
        R = self.rho_mask @ beta[self.rho_slice]
        eta = (B + D + c * B * D)[None, :] + th0[:, None] * A[None, :] + th1[:, None] * R[None, :]
        jac = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        jac[:, :, self.g_slice] = (1.0 + c * D)[None, :, None] * self.a_mask[None, :, :]
        jac[:, :, self.delta_slice] = (1.0 + c * B)[None, :, None] * self.rho_mask[None, :, :]
        jac[:, :, self.c_slice.start] = (B * D)[None, :]
        jac[:, :, self.a_slice] = th0[:, None, None] * self.a_mask[None, :, :]
        jac[:, :, self.rho_slice] = th1[:, None, None] * self.rho_mask[None, :, :]
        return np.clip(eta, -75.0, 75.0), jac

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        b = [(None, None)] * self.n_params
        b[self.g_slice.start] = (0.0, 0.0)
        b[self.delta_slice.start] = (0.0, 0.0)
        b[self.a_slice.start] = (0.0, 0.0)
        b[self.rho_slice.start] = (0.0, 0.0)
        return b

    def constraints(self) -> List[Dict[str, Any]]:
        return []

    def n_free(self) -> int:
        return (self.n - 1) + (self.M_r - 1) + 1 + (self.n - 1) + (self.M_r - 1)

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        out = np.zeros(self.n_params, dtype=np.float64)
        out[self.g_slice] = kickoff_point
        out[self.g_slice.start] = 0.0
        out[self.delta_slice] = kickoff_point
        out[self.delta_slice.start] = 0.0
        out[self.c_slice.start] = 0.0
        out[self.a_slice] = kickoff_point
        out[self.a_slice.start] = 0.0
        out[self.rho_slice] = kickoff_point
        out[self.rho_slice.start] = 0.0
        return out

    def implied_b(self, beta: np.ndarray) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64)
        B, D = self._BD(beta)
        c = float(beta[self.c_slice.start])
        return B + D + c * B * D

    def channel_curves(self, beta: np.ndarray) -> Dict[str, np.ndarray]:
        g = beta[self.g_slice]
        delta = beta[self.delta_slice]
        a = beta[self.a_slice]
        rho = beta[self.rho_slice]
        B_by_s = np.zeros(self.n + 1, dtype=np.float64)
        B_by_s[1:] = np.cumsum(g)
        A_by_s = np.zeros(self.n + 1, dtype=np.float64)
        A_by_s[1:] = np.cumsum(a)
        return {
            "s_grid": np.arange(1, self.n + 1),
            "B_s": B_by_s[1:],
            "D_r": np.cumsum(delta),
            "A_s": A_by_s[1:],
            "R_r": np.cumsum(rho),
            "r_levels": self.r_levels.copy(),
            "c_BD": np.array([beta[self.c_slice.start]]),
            "g_gaps": g.copy(),
            "delta_gaps": delta.copy(),
            "a_gaps": a.copy(),
            "rho_gaps": rho.copy(),
        }


# ---------------------------------------------------------------------------
# SCRM-r-cumB-int-ω: structured intercepts + latent interaction
#   η = B_s + D_r + c_i B_s D_r + A_s γ + R_r θ + ω_i A_s R_r θγ
# ---------------------------------------------------------------------------
class AddRCumBProdOmegaSpec(ItemModelSpec):
    """SCRM-r_cumB_int plus ω A_s R_r θγ latent interaction."""

    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name="SCRM-r_cumB_int_omega", m=m, n=n, states=states)
        self.name = meta.name
        self.interaction = "prod_omega"
        self.design_depends_on_beta = True
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.r_vals = (2 * self.h_vals - self.s_vals).astype(np.int64)
        self.r_levels = np.unique(self.r_vals)
        self.M_r = int(self.r_levels.shape[0])
        self.r_index = np.searchsorted(self.r_levels, self.r_vals).astype(np.int64)

        self.n_g = self.n_a = n
        self.n_delta = self.n_rho = self.M_r
        # g, δ, c, a, ρ, ω
        self.n_params = self.n_g + self.n_delta + 1 + self.n_a + self.n_rho + 1
        self.g_slice = slice(0, self.n_g)
        self.delta_slice = slice(self.n_g, self.n_g + self.n_delta)
        self.c_slice = slice(self.n_g + self.n_delta, self.n_g + self.n_delta + 1)
        base = self.n_g + self.n_delta + 1
        self.a_slice = slice(base, base + self.n_a)
        self.rho_slice = slice(base + self.n_a, base + self.n_a + self.n_rho)
        self.omega_slice = slice(base + self.n_a + self.n_rho, self.n_params)
        self.b_slice = None
        self.d_slice = None
        self.param_names = (
            [f"g{r}" for r in range(n)]
            + [f"delta_r{int(rv)}" for rv in self.r_levels]
            + ["c_BD"]
            + [f"a{r}" for r in range(n)]
            + [f"rho_r{int(rv)}" for rv in self.r_levels]
            + ["omega"]
        )

        self.a_mask = np.zeros((self.S, n), dtype=np.float64)
        for j in range(self.S):
            s = int(self.s_vals[j])
            if s > 0:
                self.a_mask[j, :s] = 1.0
        self.rho_mask = np.zeros((self.S, self.M_r), dtype=np.float64)
        for j in range(self.S):
            k = int(self.r_index[j])
            self.rho_mask[j, : k + 1] = 1.0

    def _BD(self, beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        B = self.a_mask @ beta[self.g_slice]
        D = self.rho_mask @ beta[self.delta_slice]
        return B, D

    def build_design(
        self,
        th0: np.ndarray,
        th1: np.ndarray,
        beta: Optional[np.ndarray] = None,
    ) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        if beta is None:
            B = np.zeros(self.S)
            D = np.zeros(self.S)
            A = np.zeros(self.S)
            R = np.zeros(self.S)
            c = 0.0
            omega = 0.0
        else:
            beta = np.asarray(beta, dtype=np.float64)
            B, D = self._BD(beta)
            A = self.a_mask @ beta[self.a_slice]
            R = self.rho_mask @ beta[self.rho_slice]
            c = float(beta[self.c_slice.start])
            omega = float(beta[self.omega_slice.start])
        pt = (th0 * th1)[:, None]
        X[:, :, self.g_slice] = (1.0 + c * D)[None, :, None] * self.a_mask[None, :, :]
        X[:, :, self.delta_slice] = (1.0 + c * B)[None, :, None] * self.rho_mask[None, :, :]
        X[:, :, self.c_slice.start] = (B * D)[None, :]
        coef_a = th0[:, None] + omega * pt * R[None, :]
        coef_r = th1[:, None] + omega * pt * A[None, :]
        X[:, :, self.a_slice] = coef_a[:, :, None] * self.a_mask[None, :, :]
        X[:, :, self.rho_slice] = coef_r[:, :, None] * self.rho_mask[None, :, :]
        X[:, :, self.omega_slice.start] = pt * (A * R)[None, :]
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def eta_and_jac(
        self, th0: np.ndarray, th1: np.ndarray, beta: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        beta = np.asarray(beta, dtype=np.float64)
        K = th0.shape[0]
        B, D = self._BD(beta)
        c = float(beta[self.c_slice.start])
        omega = float(beta[self.omega_slice.start])
        A = self.a_mask @ beta[self.a_slice]
        R = self.rho_mask @ beta[self.rho_slice]
        pt = th0 * th1
        eta = (
            (B + D + c * B * D)[None, :]
            + th0[:, None] * A[None, :]
            + th1[:, None] * R[None, :]
            + omega * pt[:, None] * (A * R)[None, :]
        )
        jac = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        jac[:, :, self.g_slice] = (1.0 + c * D)[None, :, None] * self.a_mask[None, :, :]
        jac[:, :, self.delta_slice] = (1.0 + c * B)[None, :, None] * self.rho_mask[None, :, :]
        jac[:, :, self.c_slice.start] = (B * D)[None, :]
        coef_a = th0[:, None] + omega * pt[:, None] * R[None, :]
        coef_r = th1[:, None] + omega * pt[:, None] * A[None, :]
        jac[:, :, self.a_slice] = coef_a[:, :, None] * self.a_mask[None, :, :]
        jac[:, :, self.rho_slice] = coef_r[:, :, None] * self.rho_mask[None, :, :]
        jac[:, :, self.omega_slice.start] = pt[:, None] * (A * R)[None, :]
        return np.clip(eta, -75.0, 75.0), jac

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        b = [(None, None)] * self.n_params
        b[self.g_slice.start] = (0.0, 0.0)
        b[self.delta_slice.start] = (0.0, 0.0)
        b[self.a_slice.start] = (0.0, 0.0)
        b[self.rho_slice.start] = (0.0, 0.0)
        return b

    def constraints(self) -> List[Dict[str, Any]]:
        return []

    def n_free(self) -> int:
        return (self.n - 1) + (self.M_r - 1) + 1 + (self.n - 1) + (self.M_r - 1) + 1

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        out = np.zeros(self.n_params, dtype=np.float64)
        out[self.g_slice] = kickoff_point
        out[self.g_slice.start] = 0.0
        out[self.delta_slice] = kickoff_point
        out[self.delta_slice.start] = 0.0
        out[self.c_slice.start] = 0.0
        out[self.a_slice] = kickoff_point
        out[self.a_slice.start] = 0.0
        out[self.rho_slice] = kickoff_point
        out[self.rho_slice.start] = 0.0
        out[self.omega_slice.start] = 0.0
        return out

    def implied_b(self, beta: np.ndarray) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64)
        B, D = self._BD(beta)
        c = float(beta[self.c_slice.start])
        return B + D + c * B * D

    def channel_curves(self, beta: np.ndarray) -> Dict[str, np.ndarray]:
        g = beta[self.g_slice]
        delta = beta[self.delta_slice]
        a = beta[self.a_slice]
        rho = beta[self.rho_slice]
        B_by_s = np.zeros(self.n + 1, dtype=np.float64)
        B_by_s[1:] = np.cumsum(g)
        A_by_s = np.zeros(self.n + 1, dtype=np.float64)
        A_by_s[1:] = np.cumsum(a)
        return {
            "s_grid": np.arange(1, self.n + 1),
            "B_s": B_by_s[1:],
            "D_r": np.cumsum(delta),
            "A_s": A_by_s[1:],
            "R_r": np.cumsum(rho),
            "r_levels": self.r_levels.copy(),
            "c_BD": np.array([beta[self.c_slice.start]]),
            "omega": np.array([beta[self.omega_slice.start]]),
            "g_gaps": g.copy(),
            "delta_gaps": delta.copy(),
            "a_gaps": a.copy(),
            "rho_gaps": rho.copy(),
        }


# ---------------------------------------------------------------------------
# SCRM-r-cumBh-int: cumulative intercepts on (s,h) + item product
#   η = B_s + D_h + c_i B_s D_h + A_s γ + R_r θ
# D uses the same cumulative ladder as Add's C_h (h=0..m).
# ---------------------------------------------------------------------------
class AddRCumBhProdSpec(ItemModelSpec):
    """Like SCRM-r_cumB_int, but D is cumulative on h (not r)."""

    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name="SCRM-r_cumBh_int", m=m, n=n, states=states)
        self.name = meta.name
        self.interaction = "prod"
        self.design_depends_on_beta = True
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.r_vals = (2 * self.h_vals - self.s_vals).astype(np.int64)
        self.r_levels = np.unique(self.r_vals)
        self.M_r = int(self.r_levels.shape[0])
        self.r_index = np.searchsorted(self.r_levels, self.r_vals).astype(np.int64)

        self.n_g = self.n_a = n
        self.n_delta = m + 1  # D_h gaps on h=0..m
        self.n_rho = self.M_r
        self.n_params = self.n_g + self.n_delta + 1 + self.n_a + self.n_rho
        self.g_slice = slice(0, self.n_g)
        self.delta_slice = slice(self.n_g, self.n_g + self.n_delta)
        self.c_slice = slice(self.n_g + self.n_delta, self.n_g + self.n_delta + 1)
        base = self.n_g + self.n_delta + 1
        self.a_slice = slice(base, base + self.n_a)
        self.rho_slice = slice(base + self.n_a, self.n_params)
        self.b_slice = None
        self.d_slice = None
        self.omega_slice = None
        self.param_names = (
            [f"g{r}" for r in range(n)]
            + [f"delta_h{h}" for h in range(m + 1)]
            + ["c_BD"]
            + [f"a{r}" for r in range(n)]
            + [f"rho_r{int(rv)}" for rv in self.r_levels]
        )

        self.a_mask = np.zeros((self.S, n), dtype=np.float64)
        for j in range(self.S):
            s = int(self.s_vals[j])
            if s > 0:
                self.a_mask[j, :s] = 1.0
        # cumulative on h (same design as AddSpec.c_mask)
        self.h_mask = np.zeros((self.S, m + 1), dtype=np.float64)
        for j in range(self.S):
            h = int(self.h_vals[j])
            self.h_mask[j, : h + 1] = 1.0
        self.rho_mask = np.zeros((self.S, self.M_r), dtype=np.float64)
        for j in range(self.S):
            k = int(self.r_index[j])
            self.rho_mask[j, : k + 1] = 1.0

    def _BD(self, beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        B = self.a_mask @ beta[self.g_slice]
        D = self.h_mask @ beta[self.delta_slice]
        return B, D

    def build_design(
        self,
        th0: np.ndarray,
        th1: np.ndarray,
        beta: Optional[np.ndarray] = None,
    ) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        if beta is None:
            B = np.zeros(self.S)
            D = np.zeros(self.S)
            c = 0.0
        else:
            beta = np.asarray(beta, dtype=np.float64)
            B, D = self._BD(beta)
            c = float(beta[self.c_slice.start])
        X[:, :, self.g_slice] = (1.0 + c * D)[None, :, None] * self.a_mask[None, :, :]
        X[:, :, self.delta_slice] = (1.0 + c * B)[None, :, None] * self.h_mask[None, :, :]
        X[:, :, self.c_slice.start] = (B * D)[None, :]
        X[:, :, self.a_slice] = th0[:, None, None] * self.a_mask[None, :, :]
        X[:, :, self.rho_slice] = th1[:, None, None] * self.rho_mask[None, :, :]
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def eta_and_jac(
        self, th0: np.ndarray, th1: np.ndarray, beta: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        beta = np.asarray(beta, dtype=np.float64)
        K = th0.shape[0]
        B, D = self._BD(beta)
        c = float(beta[self.c_slice.start])
        A = self.a_mask @ beta[self.a_slice]
        R = self.rho_mask @ beta[self.rho_slice]
        eta = (B + D + c * B * D)[None, :] + th0[:, None] * A[None, :] + th1[:, None] * R[None, :]
        jac = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        jac[:, :, self.g_slice] = (1.0 + c * D)[None, :, None] * self.a_mask[None, :, :]
        jac[:, :, self.delta_slice] = (1.0 + c * B)[None, :, None] * self.h_mask[None, :, :]
        jac[:, :, self.c_slice.start] = (B * D)[None, :]
        jac[:, :, self.a_slice] = th0[:, None, None] * self.a_mask[None, :, :]
        jac[:, :, self.rho_slice] = th1[:, None, None] * self.rho_mask[None, :, :]
        return np.clip(eta, -75.0, 75.0), jac

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        b = [(None, None)] * self.n_params
        b[self.g_slice.start] = (0.0, 0.0)
        b[self.delta_slice.start] = (0.0, 0.0)
        b[self.a_slice.start] = (0.0, 0.0)
        b[self.rho_slice.start] = (0.0, 0.0)
        return b

    def constraints(self) -> List[Dict[str, Any]]:
        return []

    def n_free(self) -> int:
        return (self.n - 1) + self.m + 1 + (self.n - 1) + (self.M_r - 1)

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        out = np.zeros(self.n_params, dtype=np.float64)
        out[self.g_slice] = kickoff_point
        out[self.g_slice.start] = 0.0
        out[self.delta_slice] = kickoff_point
        out[self.delta_slice.start] = 0.0
        out[self.c_slice.start] = 0.0
        out[self.a_slice] = kickoff_point
        out[self.a_slice.start] = 0.0
        out[self.rho_slice] = kickoff_point
        out[self.rho_slice.start] = 0.0
        return out

    def implied_b(self, beta: np.ndarray) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64)
        B, D = self._BD(beta)
        c = float(beta[self.c_slice.start])
        return B + D + c * B * D

    def channel_curves(self, beta: np.ndarray) -> Dict[str, np.ndarray]:
        g = beta[self.g_slice]
        delta = beta[self.delta_slice]
        a = beta[self.a_slice]
        rho = beta[self.rho_slice]
        B_by_s = np.zeros(self.n + 1, dtype=np.float64)
        B_by_s[1:] = np.cumsum(g)
        A_by_s = np.zeros(self.n + 1, dtype=np.float64)
        A_by_s[1:] = np.cumsum(a)
        return {
            "s_grid": np.arange(1, self.n + 1),
            "B_s": B_by_s[1:],
            "D_h": np.cumsum(delta),
            "h_levels": np.arange(self.m + 1),
            "A_s": A_by_s[1:],
            "R_r": np.cumsum(rho),
            "r_levels": self.r_levels.copy(),
            "c_BD": np.array([beta[self.c_slice.start]]),
            "g_gaps": g.copy(),
            "delta_gaps": delta.copy(),
            "a_gaps": a.copy(),
            "rho_gaps": rho.copy(),
        }


# ---------------------------------------------------------------------------
# SCRM_r-bd: product-only cumulative intercepts (no B+D, no free c)
#   η = B_s · D_r + A_s γ + R_r θ
# Scale ID: ||B||_2=1 on s-grid; absorb into D (normalize_params).
# ---------------------------------------------------------------------------
class AddRBDOnlySpec(ItemModelSpec):
    """SCRM-r with intercept b_u = B_s D_r only (cumulative gaps)."""

    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name="SCRM-r_bd", m=m, n=n, states=states)
        self.name = meta.name
        self.interaction = "bd"
        self.design_depends_on_beta = True
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.r_vals = (2 * self.h_vals - self.s_vals).astype(np.int64)
        self.r_levels = np.unique(self.r_vals)
        self.M_r = int(self.r_levels.shape[0])
        self.r_index = np.searchsorted(self.r_levels, self.r_vals).astype(np.int64)

        self.n_g = self.n_a = n
        self.n_delta = self.n_rho = self.M_r
        self.n_params = self.n_g + self.n_delta + self.n_a + self.n_rho
        self.g_slice = slice(0, self.n_g)
        self.delta_slice = slice(self.n_g, self.n_g + self.n_delta)
        self.a_slice = slice(self.n_g + self.n_delta, self.n_g + self.n_delta + self.n_a)
        self.rho_slice = slice(self.n_g + self.n_delta + self.n_a, self.n_params)
        self.b_slice = None
        self.d_slice = None
        self.omega_slice = None
        self.c_slice = None
        self.param_names = (
            [f"g{r}" for r in range(n)]
            + [f"delta_r{int(rv)}" for rv in self.r_levels]
            + [f"a{r}" for r in range(n)]
            + [f"rho_r{int(rv)}" for rv in self.r_levels]
        )

        self.a_mask = np.zeros((self.S, n), dtype=np.float64)
        for j in range(self.S):
            s = int(self.s_vals[j])
            if s > 0:
                self.a_mask[j, :s] = 1.0
        self.rho_mask = np.zeros((self.S, self.M_r), dtype=np.float64)
        for j in range(self.S):
            k = int(self.r_index[j])
            self.rho_mask[j, : k + 1] = 1.0

    def _BD_levels(self, beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        g = beta[self.g_slice]
        delta = beta[self.delta_slice]
        return np.cumsum(g), np.cumsum(delta)

    def _BD(self, beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        B = self.a_mask @ beta[self.g_slice]
        D = self.rho_mask @ beta[self.delta_slice]
        return B, D

    def normalize_params(self, beta: np.ndarray) -> np.ndarray:
        out = np.asarray(beta, dtype=np.float64).copy()
        B_lev, _ = self._BD_levels(out)
        nrm = float(np.linalg.norm(B_lev))
        if nrm < 1e-12:
            g = np.zeros(self.n)
            g[1:] = 1.0 / np.sqrt(max(self.n - 1, 1))
            out[self.g_slice] = g
            B_lev, _ = self._BD_levels(out)
            nrm = float(np.linalg.norm(B_lev))
        out[self.g_slice] = out[self.g_slice] / nrm
        out[self.delta_slice] = out[self.delta_slice] * nrm
        B_lev, _ = self._BD_levels(out)
        k = int(np.argmax(np.abs(B_lev)))
        if B_lev[k] < 0:
            out[self.g_slice] *= -1.0
            out[self.delta_slice] *= -1.0
        out[self.g_slice.start] = 0.0
        out[self.delta_slice.start] = 0.0
        return out

    def build_design(
        self,
        th0: np.ndarray,
        th1: np.ndarray,
        beta: Optional[np.ndarray] = None,
    ) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        if beta is None:
            B = np.zeros(self.S)
            D = np.zeros(self.S)
        else:
            B, D = self._BD(np.asarray(beta, dtype=np.float64))
        X[:, :, self.g_slice] = D[None, :, None] * self.a_mask[None, :, :]
        X[:, :, self.delta_slice] = B[None, :, None] * self.rho_mask[None, :, :]
        X[:, :, self.a_slice] = th0[:, None, None] * self.a_mask[None, :, :]
        X[:, :, self.rho_slice] = th1[:, None, None] * self.rho_mask[None, :, :]
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def eta_and_jac(
        self, th0: np.ndarray, th1: np.ndarray, beta: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        beta = np.asarray(beta, dtype=np.float64)
        K = th0.shape[0]
        B, D = self._BD(beta)
        A = self.a_mask @ beta[self.a_slice]
        R = self.rho_mask @ beta[self.rho_slice]
        eta = (B * D)[None, :] + th0[:, None] * A[None, :] + th1[:, None] * R[None, :]
        jac = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        jac[:, :, self.g_slice] = D[None, :, None] * self.a_mask[None, :, :]
        jac[:, :, self.delta_slice] = B[None, :, None] * self.rho_mask[None, :, :]
        jac[:, :, self.a_slice] = th0[:, None, None] * self.a_mask[None, :, :]
        jac[:, :, self.rho_slice] = th1[:, None, None] * self.rho_mask[None, :, :]
        return np.clip(eta, -75.0, 75.0), jac

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        b = [(None, None)] * self.n_params
        b[self.g_slice.start] = (0.0, 0.0)
        b[self.delta_slice.start] = (0.0, 0.0)
        b[self.a_slice.start] = (0.0, 0.0)
        b[self.rho_slice.start] = (0.0, 0.0)
        return b

    def constraints(self) -> List[Dict[str, Any]]:
        return []

    def n_free(self) -> int:
        return (self.n - 1) + (self.M_r - 1) - 1 + (self.n - 1) + (self.M_r - 1)

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        out = np.zeros(self.n_params, dtype=np.float64)
        out[self.g_slice] = kickoff_point
        out[self.g_slice.start] = 0.0
        out[self.delta_slice] = kickoff_point
        out[self.delta_slice.start] = 0.0
        out[self.a_slice] = kickoff_point
        out[self.a_slice.start] = 0.0
        out[self.rho_slice] = kickoff_point
        out[self.rho_slice.start] = 0.0
        return self.normalize_params(out)

    def implied_b(self, beta: np.ndarray) -> np.ndarray:
        B, D = self._BD(np.asarray(beta, dtype=np.float64))
        return B * D

    def channel_curves(self, beta: np.ndarray) -> Dict[str, np.ndarray]:
        B_lev, D_lev = self._BD_levels(np.asarray(beta, dtype=np.float64))
        a = beta[self.a_slice]
        rho = beta[self.rho_slice]
        A_by_s = np.zeros(self.n + 1, dtype=np.float64)
        A_by_s[1:] = np.cumsum(a)
        return {
            "s_grid": np.arange(1, self.n + 1),
            "B_s": B_lev.copy(),
            "D_r": D_lev.copy(),
            "A_s": A_by_s[1:],
            "R_r": np.cumsum(rho),
            "r_levels": self.r_levels.copy(),
            "g_gaps": beta[self.g_slice].copy(),
            "delta_gaps": beta[self.delta_slice].copy(),
            "a_gaps": a.copy(),
            "rho_gaps": rho.copy(),
        }


# ---------------------------------------------------------------------------
# SCRM_r-arc: product intercept b_u = c · A_s · R_r  (+1 scale per item)
#   η = c A_s R_r + A_s γ + R_r θ
# A,R share SCRM_r cumulative gaps; nonlinear in β → eta_and_jac.
# ---------------------------------------------------------------------------
class AddRProdBSpec(ItemModelSpec):
    """SCRM-r with intercept proportional to A_s R_r (one scale c per item)."""

    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name="SCRM-r_arc", m=m, n=n, states=states)
        self.name = meta.name
        self.interaction = "none"
        self.design_depends_on_beta = True
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.r_vals = (2 * self.h_vals - self.s_vals).astype(np.int64)
        self.r_levels = np.unique(self.r_vals)
        self.M_r = int(self.r_levels.shape[0])
        self.r_index = np.searchsorted(self.r_levels, self.r_vals).astype(np.int64)

        self.n_a, self.n_rho = n, self.M_r
        self.n_params = self.n_a + self.n_rho + 1
        self.a_slice = slice(0, self.n_a)
        self.rho_slice = slice(self.n_a, self.n_a + self.n_rho)
        self.c_slice = slice(self.n_a + self.n_rho, self.n_params)
        self.b_slice = None
        self.d_slice = None
        self.omega_slice = None
        self.param_names = (
            [f"a{r}" for r in range(n)]
            + [f"rho_r{int(rv)}" for rv in self.r_levels]
            + ["c_AR"]
        )

        self.a_mask = np.zeros((self.S, n), dtype=np.float64)
        for j in range(self.S):
            s = int(self.s_vals[j])
            if s > 0:
                self.a_mask[j, :s] = 1.0
        self.rho_mask = np.zeros((self.S, self.M_r), dtype=np.float64)
        for j in range(self.S):
            k = int(self.r_index[j])
            self.rho_mask[j, : k + 1] = 1.0

    def _channel_AR(self, beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        A = self.a_mask @ beta[self.a_slice]
        R = self.rho_mask @ beta[self.rho_slice]
        return A, R

    def build_design(
        self,
        th0: np.ndarray,
        th1: np.ndarray,
        beta: Optional[np.ndarray] = None,
    ) -> DesignBundle:
        """Linearized design at current β (E-step / diagnostics); M-step uses eta_and_jac."""
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        if beta is None:
            A = np.zeros(self.S, dtype=np.float64)
            R = np.zeros(self.S, dtype=np.float64)
            c = 0.0
        else:
            beta = np.asarray(beta, dtype=np.float64)
            A, R = self._channel_AR(beta)
            c = float(beta[self.c_slice.start])
        # ∂η/∂a ≈ (γ + c R) M^a ; ∂η/∂ρ ≈ (θ + c A) M^ρ ; ∂η/∂c = A R
        X[:, :, self.a_slice] = (th0[:, None] + c * R[None, :])[:, :, None] * self.a_mask[None, :, :]
        X[:, :, self.rho_slice] = (th1[:, None] + c * A[None, :])[:, :, None] * self.rho_mask[None, :, :]
        X[:, :, self.c_slice.start] = (A * R)[None, :]
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def eta_and_jac(
        self, th0: np.ndarray, th1: np.ndarray, beta: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        beta = np.asarray(beta, dtype=np.float64)
        K = th0.shape[0]
        A, R = self._channel_AR(beta)
        c = float(beta[self.c_slice.start])
        eta = c * (A * R)[None, :] + th0[:, None] * A[None, :] + th1[:, None] * R[None, :]
        jac = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        coef_a = th0[:, None] + c * R[None, :]
        coef_r = th1[:, None] + c * A[None, :]
        jac[:, :, self.a_slice] = coef_a[:, :, None] * self.a_mask[None, :, :]
        jac[:, :, self.rho_slice] = coef_r[:, :, None] * self.rho_mask[None, :, :]
        jac[:, :, self.c_slice.start] = (A * R)[None, :]
        return np.clip(eta, -75.0, 75.0), jac

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        b = [(None, None)] * self.n_params
        b[self.a_slice.start] = (0.0, 0.0)
        b[self.rho_slice.start] = (0.0, 0.0)
        return b

    def constraints(self) -> List[Dict[str, Any]]:
        return []

    def n_free(self) -> int:
        return (self.n - 1) + (self.M_r - 1) + 1

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        # small positive gaps + tiny c; softmax level free
        out = np.zeros(self.n_params, dtype=np.float64)
        out[self.a_slice] = kickoff_point
        out[self.a_slice.start] = 0.0
        out[self.rho_slice] = kickoff_point
        out[self.rho_slice.start] = 0.0
        out[self.c_slice.start] = 0.0
        return out

    def implied_b(self, beta: np.ndarray) -> np.ndarray:
        A, R = self._channel_AR(np.asarray(beta, dtype=np.float64))
        c = float(beta[self.c_slice.start])
        return c * A * R

    def channel_curves(self, beta: np.ndarray) -> Dict[str, np.ndarray]:
        a = beta[self.a_slice]
        rho = beta[self.rho_slice]
        A_by_s = np.zeros(self.n + 1, dtype=np.float64)
        A_by_s[1:] = np.cumsum(a)
        return {
            "s_grid": np.arange(1, self.n + 1),
            "A_s": A_by_s[1:],
            "r_levels": self.r_levels.copy(),
            "R_r": np.cumsum(rho),
            "a_gaps": a.copy(),
            "rho_gaps": rho.copy(),
            "c_AR": np.array([beta[self.c_slice.start]]),
        }


# ---------------------------------------------------------------------------
# SCRM_r-sh: multiplicative intercept b_u = b_i · s · h
#   η = b_i s h + A_s γ + R_r θ
# Linear in parameters (s,h known); +1 scale per item.
# ---------------------------------------------------------------------------
class AddRSHBSpec(ItemModelSpec):
    """SCRM-r with intercept b_i·s·h (one scale per item)."""

    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name="SCRM-r_sh", m=m, n=n, states=states)
        self.name = meta.name
        self.interaction = "none"
        self.design_depends_on_beta = False
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.r_vals = (2 * self.h_vals - self.s_vals).astype(np.int64)
        self.r_levels = np.unique(self.r_vals)
        self.M_r = int(self.r_levels.shape[0])
        self.r_index = np.searchsorted(self.r_levels, self.r_vals).astype(np.int64)
        self.sh_vals = (self.s_vals.astype(np.float64) * self.h_vals.astype(np.float64))

        self.n_a, self.n_rho = n, self.M_r
        self.n_params = self.n_a + self.n_rho + 1
        self.a_slice = slice(0, self.n_a)
        self.rho_slice = slice(self.n_a, self.n_a + self.n_rho)
        self.b_sh_slice = slice(self.n_a + self.n_rho, self.n_params)
        self.b_slice = None
        self.d_slice = None
        self.omega_slice = None
        self.param_names = (
            [f"a{r}" for r in range(n)]
            + [f"rho_r{int(rv)}" for rv in self.r_levels]
            + ["b_sh"]
        )

        self.a_mask = np.zeros((self.S, n), dtype=np.float64)
        for j in range(self.S):
            s = int(self.s_vals[j])
            if s > 0:
                self.a_mask[j, :s] = 1.0
        self.rho_mask = np.zeros((self.S, self.M_r), dtype=np.float64)
        for j in range(self.S):
            k = int(self.r_index[j])
            self.rho_mask[j, : k + 1] = 1.0

    def build_design(
        self,
        th0: np.ndarray,
        th1: np.ndarray,
        beta: Optional[np.ndarray] = None,
    ) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        X[:, :, self.a_slice] = th0[:, None, None] * self.a_mask[None, :, :]
        X[:, :, self.rho_slice] = th1[:, None, None] * self.rho_mask[None, :, :]
        X[:, :, self.b_sh_slice.start] = self.sh_vals[None, :]
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        b = [(None, None)] * self.n_params
        b[self.a_slice.start] = (0.0, 0.0)
        b[self.rho_slice.start] = (0.0, 0.0)
        return b

    def constraints(self) -> List[Dict[str, Any]]:
        return []

    def n_free(self) -> int:
        return (self.n - 1) + (self.M_r - 1) + 1

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        counts = response_state_counts(self.S, response)
        y = np.log(np.maximum(counts.astype(np.float64), 0.5))
        y = y - y.mean()
        x = self.sh_vals - self.sh_vals.mean()
        denom = float(np.dot(x, x))
        b_sh = float(np.dot(x, y) / denom) * kickoff_point if denom > 1e-12 else 0.0
        out = np.zeros(self.n_params, dtype=np.float64)
        out[self.a_slice] = kickoff_point
        out[self.a_slice.start] = 0.0
        out[self.rho_slice] = kickoff_point
        out[self.rho_slice.start] = 0.0
        out[self.b_sh_slice.start] = b_sh
        return out

    def implied_b(self, beta: np.ndarray) -> np.ndarray:
        return float(beta[self.b_sh_slice.start]) * self.sh_vals

    def channel_curves(self, beta: np.ndarray) -> Dict[str, np.ndarray]:
        a = beta[self.a_slice]
        rho = beta[self.rho_slice]
        A_by_s = np.zeros(self.n + 1, dtype=np.float64)
        A_by_s[1:] = np.cumsum(a)
        return {
            "s_grid": np.arange(1, self.n + 1),
            "A_s": A_by_s[1:],
            "r_levels": self.r_levels.copy(),
            "R_r": np.cumsum(rho),
            "a_gaps": a.copy(),
            "rho_gaps": rho.copy(),
            "b_sh": np.array([beta[self.b_sh_slice.start]]),
        }


# ---------------------------------------------------------------------------
# SCRM_r-b1b2: b_u = b_{1i} + b_{2i}·s·h
#   Enforce ∑_u b_{2i} s_u h_u = 0 by coding b2ish = b2·(sh − mean(sh)).
#   b1 is multinomial level (non-identified) → fixed at 0; free param is b2.
#   η = b2 (s h − \bar{sh}) + A_s γ + R_r θ
# ---------------------------------------------------------------------------
class AddRB1B2SHSpec(ItemModelSpec):
    """SCRM-r with b1i + b2i·s·h intercepts (∑ b2ish = 0 within item)."""

    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name="SCRM-r_b1b2", m=m, n=n, states=states)
        self.name = meta.name
        self.interaction = "none"
        self.design_depends_on_beta = False
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.r_vals = (2 * self.h_vals - self.s_vals).astype(np.int64)
        self.r_levels = np.unique(self.r_vals)
        self.M_r = int(self.r_levels.shape[0])
        self.r_index = np.searchsorted(self.r_levels, self.r_vals).astype(np.int64)
        self.sh_vals = self.s_vals.astype(np.float64) * self.h_vals.astype(np.float64)
        # centered so ∑_u b2·sh_c = 0 for any b2
        self.sh_c = self.sh_vals - float(self.sh_vals.mean())

        self.n_a, self.n_rho = n, self.M_r
        # [a..., rho..., b1, b2]; b1 fixed at 0
        self.n_params = self.n_a + self.n_rho + 2
        self.a_slice = slice(0, self.n_a)
        self.rho_slice = slice(self.n_a, self.n_a + self.n_rho)
        base = self.n_a + self.n_rho
        self.b1_slice = slice(base, base + 1)
        self.b2_slice = slice(base + 1, base + 2)
        self.b_slice = None
        self.d_slice = None
        self.omega_slice = None
        self.param_names = (
            [f"a{r}" for r in range(n)]
            + [f"rho_r{int(rv)}" for rv in self.r_levels]
            + ["b1", "b2"]
        )

        self.a_mask = np.zeros((self.S, n), dtype=np.float64)
        for j in range(self.S):
            s = int(self.s_vals[j])
            if s > 0:
                self.a_mask[j, :s] = 1.0
        self.rho_mask = np.zeros((self.S, self.M_r), dtype=np.float64)
        for j in range(self.S):
            k = int(self.r_index[j])
            self.rho_mask[j, : k + 1] = 1.0

    def build_design(
        self,
        th0: np.ndarray,
        th1: np.ndarray,
        beta: Optional[np.ndarray] = None,
    ) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        X[:, :, self.a_slice] = th0[:, None, None] * self.a_mask[None, :, :]
        X[:, :, self.rho_slice] = th1[:, None, None] * self.rho_mask[None, :, :]
        X[:, :, self.b1_slice.start] = 1.0
        X[:, :, self.b2_slice.start] = self.sh_c[None, :]
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        b = [(None, None)] * self.n_params
        b[self.a_slice.start] = (0.0, 0.0)
        b[self.rho_slice.start] = (0.0, 0.0)
        # multinomial level: fix b1=0 (∑ b2ish=0 already centers the sh term)
        b[self.b1_slice.start] = (0.0, 0.0)
        return b

    def constraints(self) -> List[Dict[str, Any]]:
        return []

    def n_free(self) -> int:
        # b1 fixed; b2 free + (n-1) a + (M_r-1) ρ
        return 1 + (self.n - 1) + (self.M_r - 1)

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        counts = response_state_counts(self.S, response)
        y = np.log(np.maximum(counts.astype(np.float64), 0.5))
        y = y - y.mean()
        x = self.sh_c
        denom = float(np.dot(x, x))
        b2 = float(np.dot(x, y) / denom) * kickoff_point if denom > 1e-12 else 0.0
        out = np.zeros(self.n_params, dtype=np.float64)
        out[self.a_slice] = kickoff_point
        out[self.a_slice.start] = 0.0
        out[self.rho_slice] = kickoff_point
        out[self.rho_slice.start] = 0.0
        out[self.b1_slice.start] = 0.0
        out[self.b2_slice.start] = b2
        return out

    def implied_b(self, beta: np.ndarray) -> np.ndarray:
        """b1 + b2·s·h with ∑ b2ish = 0 (centered sh)."""
        b1 = float(beta[self.b1_slice.start])
        b2 = float(beta[self.b2_slice.start])
        return b1 + b2 * self.sh_c

    def channel_curves(self, beta: np.ndarray) -> Dict[str, np.ndarray]:
        a = beta[self.a_slice]
        rho = beta[self.rho_slice]
        A_by_s = np.zeros(self.n + 1, dtype=np.float64)
        A_by_s[1:] = np.cumsum(a)
        return {
            "s_grid": np.arange(1, self.n + 1),
            "A_s": A_by_s[1:],
            "r_levels": self.r_levels.copy(),
            "R_r": np.cumsum(rho),
            "a_gaps": a.copy(),
            "rho_gaps": rho.copy(),
            "b1": np.array([beta[self.b1_slice.start]]),
            "b2": np.array([beta[self.b2_slice.start]]),
        }


# ---------------------------------------------------------------------------
# SCRM_r-bsbh: rank-1 multiplicative intercepts b_u = α_s · β_h
#   η = α_s β_h + A_s γ + R_r θ
# ID: ∑_s α_s = 0, ∑_h β_h = 0, ||α||_2 = 1 (sign: α_{argmax|α|} ≥ 0).
# ---------------------------------------------------------------------------
class AddRMulBHSpec(ItemModelSpec):
    """SCRM-r with b_u = α_s β_h (per-level factors, sum-zero + unit α)."""

    def __init__(self, m: int, n: int, states: Sequence[Tuple[int, int]]):
        meta = SpecMeta(name="SCRM-r_bsbh", m=m, n=n, states=states)
        self.name = meta.name
        self.interaction = "none"
        self.design_depends_on_beta = True
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.r_vals = (2 * self.h_vals - self.s_vals).astype(np.int64)
        self.r_levels = np.unique(self.r_vals)
        self.M_r = int(self.r_levels.shape[0])
        self.r_index = np.searchsorted(self.r_levels, self.r_vals).astype(np.int64)
        self.s_index = (self.s_vals - 1).astype(np.int64)  # s=1..n → 0..n-1
        self.h_index = self.h_vals.astype(np.int64)        # h=0..m

        self.n_alpha, self.n_beta_h = n, m + 1
        self.n_a, self.n_rho = n, self.M_r
        self.n_params = self.n_alpha + self.n_beta_h + self.n_a + self.n_rho
        self.alpha_slice = slice(0, self.n_alpha)
        self.beta_h_slice = slice(self.n_alpha, self.n_alpha + self.n_beta_h)
        self.a_slice = slice(
            self.n_alpha + self.n_beta_h,
            self.n_alpha + self.n_beta_h + self.n_a,
        )
        self.rho_slice = slice(
            self.n_alpha + self.n_beta_h + self.n_a,
            self.n_params,
        )
        self.b_slice = None
        self.d_slice = None
        self.omega_slice = None
        self.param_names = (
            [f"alpha_s{s}" for s in range(1, n + 1)]
            + [f"beta_h{h}" for h in range(m + 1)]
            + [f"a{r}" for r in range(n)]
            + [f"rho_r{int(rv)}" for rv in self.r_levels]
        )

        self.a_mask = np.zeros((self.S, n), dtype=np.float64)
        for j in range(self.S):
            s = int(self.s_vals[j])
            if s > 0:
                self.a_mask[j, :s] = 1.0
        self.rho_mask = np.zeros((self.S, self.M_r), dtype=np.float64)
        for j in range(self.S):
            k = int(self.r_index[j])
            self.rho_mask[j, : k + 1] = 1.0

    def _factors(self, beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return beta[self.alpha_slice], beta[self.beta_h_slice]

    def _channel_AR(self, beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        A = self.a_mask @ beta[self.a_slice]
        R = self.rho_mask @ beta[self.rho_slice]
        return A, R

    def normalize_params(self, beta: np.ndarray) -> np.ndarray:
        """∑α=∑β=0, ||α||=1, sign(α_k)≥0 for k=argmax|α|."""
        out = np.asarray(beta, dtype=np.float64).copy()
        alpha = out[self.alpha_slice]
        beta_h = out[self.beta_h_slice]
        alpha = alpha - alpha.mean()
        beta_h = beta_h - beta_h.mean()
        nrm = float(np.linalg.norm(alpha))
        if nrm > 1e-12:
            alpha = alpha / nrm
            beta_h = beta_h * nrm
        k = int(np.argmax(np.abs(alpha)))
        if alpha[k] < 0:
            alpha = -alpha
            beta_h = -beta_h
        out[self.alpha_slice] = alpha
        out[self.beta_h_slice] = beta_h
        return out

    def build_design(
        self,
        th0: np.ndarray,
        th1: np.ndarray,
        beta: Optional[np.ndarray] = None,
    ) -> DesignBundle:
        K = th0.shape[0]
        X = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        if beta is None:
            alpha = np.zeros(self.n_alpha)
            beta_h = np.zeros(self.n_beta_h)
        else:
            alpha, beta_h = self._factors(np.asarray(beta, dtype=np.float64))
        for j in range(self.S):
            si = int(self.s_index[j])
            hi = int(self.h_index[j])
            X[:, j, self.alpha_slice.start + si] = beta_h[hi]
            X[:, j, self.beta_h_slice.start + hi] = alpha[si]
        X[:, :, self.a_slice] = th0[:, None, None] * self.a_mask[None, :, :]
        X[:, :, self.rho_slice] = th1[:, None, None] * self.rho_mask[None, :, :]
        return DesignBundle(X=X, offset=np.zeros((K, self.S), dtype=np.float64))

    def eta_and_jac(
        self, th0: np.ndarray, th1: np.ndarray, beta: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        beta = np.asarray(beta, dtype=np.float64)
        K = th0.shape[0]
        alpha, beta_h = self._factors(beta)
        A, R = self._channel_AR(beta)
        b_u = alpha[self.s_index] * beta_h[self.h_index]
        eta = b_u[None, :] + th0[:, None] * A[None, :] + th1[:, None] * R[None, :]
        jac = np.zeros((K, self.S, self.n_params), dtype=np.float64)
        for j in range(self.S):
            si = int(self.s_index[j])
            hi = int(self.h_index[j])
            jac[:, j, self.alpha_slice.start + si] = beta_h[hi]
            jac[:, j, self.beta_h_slice.start + hi] = alpha[si]
        jac[:, :, self.a_slice] = th0[:, None, None] * self.a_mask[None, :, :]
        jac[:, :, self.rho_slice] = th1[:, None, None] * self.rho_mask[None, :, :]
        return np.clip(eta, -75.0, 75.0), jac

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        b = [(None, None)] * self.n_params
        b[self.a_slice.start] = (0.0, 0.0)
        b[self.rho_slice.start] = (0.0, 0.0)
        return b

    def constraints(self) -> List[Dict[str, Any]]:
        cons = []
        for sl in (self.alpha_slice, self.beta_h_slice):
            c = np.zeros(self.n_params)
            c[sl] = 1.0
            cons.append({"type": "eq", "fun": lambda p, c=c: float(c @ p), "jac": lambda p, c=c: c})
        # ||α||^2 = 1
        def fun_norm(p, sl=self.alpha_slice):
            a = p[sl]
            return float(np.dot(a, a) - 1.0)

        def jac_norm(p, sl=self.alpha_slice):
            g = np.zeros(self.n_params)
            g[sl] = 2.0 * p[sl]
            return g

        cons.append({"type": "eq", "fun": fun_norm, "jac": jac_norm})
        return cons

    def n_free(self) -> int:
        # (n-1) α + m β_h − 1 scale + (n-1) a + (M_r-1) ρ
        return (self.n - 1) + self.m - 1 + (self.n - 1) + (self.M_r - 1)

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        counts = response_state_counts(self.S, response)
        # incomplete (s,h) matrix of centered log-counts → rank-1 SVD
        M = np.zeros((self.n, self.m + 1), dtype=np.float64)
        W = np.zeros_like(M)
        y = np.log(np.maximum(counts.astype(np.float64), 0.5))
        y = y - y.mean()
        for j in range(self.S):
            si, hi = int(self.s_index[j]), int(self.h_index[j])
            M[si, hi] = y[j]
            W[si, hi] = 1.0
        # fill missing with 0 (already); SVD
        try:
            U, S, Vt = np.linalg.svd(M, full_matrices=False)
            alpha = U[:, 0] * np.sqrt(max(S[0], 0.0))
            beta_h = Vt[0, :] * np.sqrt(max(S[0], 0.0))
        except np.linalg.LinAlgError:
            alpha = np.linspace(-1.0, 1.0, self.n)
            beta_h = np.linspace(-1.0, 1.0, self.m + 1)
        # only levels with data keep mass
        if W.sum(axis=1).min() == 0:
            alpha = alpha * (W.sum(axis=1) > 0)
        if W.sum(axis=0).min() == 0:
            beta_h = beta_h * (W.sum(axis=0) > 0)
        out = np.zeros(self.n_params, dtype=np.float64)
        out[self.alpha_slice] = alpha * kickoff_point
        out[self.beta_h_slice] = beta_h * kickoff_point
        out[self.a_slice] = kickoff_point
        out[self.a_slice.start] = 0.0
        out[self.rho_slice] = kickoff_point
        out[self.rho_slice.start] = 0.0
        return self.normalize_params(out)

    def implied_b(self, beta: np.ndarray) -> np.ndarray:
        alpha, beta_h = self._factors(np.asarray(beta, dtype=np.float64))
        return alpha[self.s_index] * beta_h[self.h_index]

    def channel_curves(self, beta: np.ndarray) -> Dict[str, np.ndarray]:
        a = beta[self.a_slice]
        rho = beta[self.rho_slice]
        A_by_s = np.zeros(self.n + 1, dtype=np.float64)
        A_by_s[1:] = np.cumsum(a)
        return {
            "s_grid": np.arange(1, self.n + 1),
            "A_s": A_by_s[1:],
            "r_levels": self.r_levels.copy(),
            "R_r": np.cumsum(rho),
            "a_gaps": a.copy(),
            "rho_gaps": rho.copy(),
            "alpha_s": beta[self.alpha_slice].copy(),
            "beta_h": beta[self.beta_h_slice].copy(),
        }


def make_item_specs(
    model: str,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    **kwargs,
) -> List[ItemModelSpec]:
    """Build per-item specs. Names include SCRM-r/L3r/SCRM-r-int, SCRM-h/L3, L0–L1, M*."""
    key = model.strip().upper().replace("-", "_").replace("Δ", "DELTA").replace("δ", "DELTA")
    aliases = {
        "L0": "L0",
        "M0": "L0",
        "L0DELTA": "L0delta",
        "L0_DELTA": "L0delta",
        "M1": "M1",
        "COMP_M1": "M1",
        "L0D_ITEM": "M1",
        "M2": "M2",
        "COMP_M2": "M2",
        "L1": "L1",
        "SCRM": "L1",
        "L1_SCRM": "L1",
        "SCRM_H": "SCRM-h",
        "SCRM-h": "SCRM-h",
        "ADD": "SCRM-h",
        "SCRM_H_ADD": "SCRM-h",
        "SCRM-h_ADD": "SCRM-h",
        "SCRM_HR": "SCRM-r",
        "SCRM_R": "SCRM-r",
        "SCRM-hR": "SCRM-r",
        "SCRM-h_R": "SCRM-r",
        "ADDR": "SCRM-r",
        "ADD_R": "SCRM-r",
        "L3": "L3",
        "ADDINTERACT": "L3",
        "ADD_INTERACT": "L3",
        "L3_ADDINTERACT": "L3",
        "L3R": "L3r",
        "L3_R": "L3r",
        "ADDR_INTERACT": "L3r",
        "ADDR_DU": "L3r",
        "SCRM-hR_INT": "SCRM-r_int",
        "SCRM-hRINT": "SCRM-r_int",
        "SCRM-hR_OMEGA": "SCRM-r_int",
        "ADDR_OMEGA": "SCRM-r_int",
        "ADDR_INT": "SCRM-r_int",
        "SCRM-hR_SR": "SCRM-r_sr",
        "SCRM-hRSR": "SCRM-r_sr",
        "ADDR_SR": "SCRM-r_sr",
        "SCRM-hR_STRUCT": "SCRM-r_sr",
        "SCRM-hR_STRUCTB": "SCRM-r_sr",
        "SCRM-hR_CUMB": "SCRM-r_sr",
        "SCRM-hRCUMB": "SCRM-r_sr",
        "ADDR_CUMB": "SCRM-r_sr",
        "SCRM-hR_CUM": "SCRM-r_sr",
        "SCRM-hR_CUMB_INT": "SCRM-r_cumB_int",
        "SCRM-hRCUMBINT": "SCRM-r_cumB_int",
        "ADDR_CUMB_INT": "SCRM-r_cumB_int",
        "SCRM-hR_CUMB_INT_OMEGA": "SCRM-r_cumB_int_omega",
        "SCRM-hR_CUMB_INT_W": "SCRM-r_cumB_int_omega",
        "SCRM-hRCUMBINTOMEGA": "SCRM-r_cumB_int_omega",
        "ADDR_CUMB_INT_OMEGA": "SCRM-r_cumB_int_omega",
        "SCRM-hR_CUMBINT_OMEGA": "SCRM-r_cumB_int_omega",
        "SCRM-hR_CUMBH_INT": "SCRM-r_cumBh_int",
        "SCRM-hRCUMBHINT": "SCRM-r_cumBh_int",
        "ADDR_CUMBH_INT": "SCRM-r_cumBh_int",
        "SCRM-hR_CUMB_H_INT": "SCRM-r_cumBh_int",
        "SCRM-hR_BDH_INT": "SCRM-r_cumBh_int",
        "SCRM-hR_BD": "SCRM-r_bd",
        "SCRM-hRBD": "SCRM-r_bd",
        "ADDR_BD": "SCRM-r_bd",
        "SCRM-hR_BDPROD": "SCRM-r_bd",
        "SCRM-hR_BSDR": "SCRM-r_bd",
        "SCRM-hR_ONLYBD": "SCRM-r_bd",
        "SCRM-hR_ARC": "SCRM-r_arc",
        "SCRM-hRARC": "SCRM-r_arc",
        "ADDR_ARC": "SCRM-r_arc",
        "SCRM-hR_C": "SCRM-r_arc",
        "SCRM-hR_PROD": "SCRM-r_arc",
        "ADDR_PROD": "SCRM-r_arc",
        "SCRM-hR_SH": "SCRM-r_sh",
        "SCRM-hRSH": "SCRM-r_sh",
        "ADDR_SH": "SCRM-r_sh",
        "SCRM-hR_BSH": "SCRM-r_sh",
        "SCRM-hR_SXH": "SCRM-r_sh",
        "SCRM-hR_B1B2": "SCRM-r_b1b2",
        "SCRM-hRB1B2": "SCRM-r_b1b2",
        "ADDR_B1B2": "SCRM-r_b1b2",
        "SCRM-hR_B1B2SH": "SCRM-r_b1b2",
        "SCRM-hR_TESTLET": "SCRM-r_testlet",
        "SCRM-hRTESTLET": "SCRM-r_testlet",
        "ADDR_TESTLET": "SCRM-r_testlet",
        "SCRM-hR_TL": "SCRM-r_testlet",
        "SCRM-hR_BSBH": "SCRM-r_bsbh",
        "SCRM-hRBSBH": "SCRM-r_bsbh",
        "ADDR_BSBH": "SCRM-r_bsbh",
        "SCRM-hR_MUL": "SCRM-r_bsbh",
        "SCRM-hR_ALPHABETA": "SCRM-r_bsbh",
        "ADDR_MUL_SH": "SCRM-r_bsbh",
    }
    kind = aliases.get(key, key)
    specs: List[ItemModelSpec] = []
    for m, n, states in zip(m_design, n_design, state_design):
        m_i, n_i = int(m), int(n)
        if kind == "L0":
            specs.append(L0Spec(m_i, n_i, states))
        elif kind == "L0delta":
            specs.append(L0DeltaSpec(m_i, n_i, states))
        elif kind == "M1":
            specs.append(CompM1Spec(m_i, n_i, states))
        elif kind == "M2":
            specs.append(CompM2Spec(m_i, n_i, states))
        elif kind == "L1":
            specs.append(
                SCRMSpec(
                    m_i,
                    n_i,
                    states,
                    under_lambda_bound=kwargs.get("under_lambda_bound"),
                    boundset=kwargs.get("boundset", (None, None)),
                )
            )
        elif kind == "SCRM-h":
            specs.append(
                AddSpec(
                    m_i,
                    n_i,
                    states,
                    use_interaction=False,
                    c_nonneg=bool(kwargs.get("c_nonneg", False)),
                )
            )
        elif kind == "SCRM-r":
            specs.append(AddRSpec(m_i, n_i, states, interaction=None))
        elif kind == "L3":
            specs.append(
                AddSpec(
                    m_i,
                    n_i,
                    states,
                    use_interaction=True,
                    c_nonneg=bool(kwargs.get("c_nonneg", False)),
                )
            )
        elif kind == "L3r":
            specs.append(AddRSpec(m_i, n_i, states, interaction="du"))
        elif kind == "SCRM-r_int":
            specs.append(AddRSpec(m_i, n_i, states, interaction="omega"))
        elif kind == "SCRM-r_sr":
            specs.append(AddRStructBSpec(m_i, n_i, states))
        elif kind == "SCRM-r_cumB_int":
            specs.append(AddRCumBProdSpec(m_i, n_i, states))
        elif kind == "SCRM-r_cumB_int_omega":
            specs.append(AddRCumBProdOmegaSpec(m_i, n_i, states))
        elif kind == "SCRM-r_cumBh_int":
            specs.append(AddRCumBhProdSpec(m_i, n_i, states))
        elif kind == "SCRM-r_bd":
            specs.append(AddRBDOnlySpec(m_i, n_i, states))
        elif kind == "SCRM-r_arc":
            specs.append(AddRProdBSpec(m_i, n_i, states))
        elif kind == "SCRM-r_sh":
            specs.append(AddRSHBSpec(m_i, n_i, states))
        elif kind == "SCRM-r_b1b2":
            specs.append(AddRB1B2SHSpec(m_i, n_i, states))
        elif kind == "SCRM-r_testlet":
            specs.append(
                AddRTestletSpec(
                    m_i,
                    n_i,
                    states,
                    f_mode=kwargs.get("testlet_f", kwargs.get("f_mode", "s")),
                    common_lambda=bool(kwargs.get("common_lambda", False)),
                )
            )
        elif kind == "SCRM-r_bsbh":
            specs.append(AddRMulBHSpec(m_i, n_i, states))
        else:
            raise ValueError(f"Unknown model {model!r}; choose from {sorted(set(aliases))}")
    return specs


def model_registry() -> Dict[str, str]:
    return {
        "L0 / M0": "τ_u + a(2h−s)θ + s γ",
        "M1": "τ_u + a(2h−s)θ + d·s·γ",
        "M2": "τ_u + [a(2h−s)+δ_u]θ + d_u·s·γ",
        "L0delta": "τ_u + [a(2h−s)+δ_u]θ + s γ",
        "L1 / SCRM": "τ_u + λ_s γ + ζ_h θ",
        "SCRM-h / Add": "b_u + A_s γ + C_h θ",
        "SCRM-r": "b_u + A_s γ + R_{2h−s} θ",
        "SCRM-r_sr / SCRM-r_cumB": "B_s + D_r + A_s γ + R_r θ  (cumul. intercepts on s,r)",
        "SCRM-r_cumB_int": "B_s + D_r + c_i B_s D_r + A_s γ + R_r θ",
        "SCRM-r_cumB_int_omega": "B_s + D_r + c_i B_s D_r + A_s γ + R_r θ + ω_i A_s R_r θγ",
        "SCRM-r_cumBh_int": "B_s + D_h + c_i B_s D_h + A_s γ + R_r θ",
        "SCRM-r_bd": "B_s D_r + A_s γ + R_r θ  (product-only cumul. intercepts)",
        "SCRM-r_arc": "c A_s R_r + A_s γ + R_r θ  (+1 product intercept)",
        "SCRM-r_sh": "b_i s h + A_s γ + R_r θ  (+1 multiplicative intercept)",
        "SCRM-r_b1b2": "b1i + b2i(sh−mean) + A_s γ + R_r θ  (∑b2ish=0)",
        "SCRM-r_testlet": "SCRM-r + λ_i f(u) ξ  (f∈{s,r,a,sh}; sh=centered s·h)",
        "SCRM-r_bsbh": "α_s β_h + A_s γ + R_r θ  (rank-1 intercepts, ∑α=∑β=0)",
        "L3 / AddInteract": "SCRM-h + d_u θ γ",
        "L3r": "SCRM-r + d_u θ γ",
        "SCRM-r_int": "SCRM-r + ω A_s R_r θ γ  (+1 structured interact)",
    }
