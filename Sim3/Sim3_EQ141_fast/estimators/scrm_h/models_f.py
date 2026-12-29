"""SCRM-hf (SCRM-hfactor): P(s,key|γ,θ) = P(s|γ) P(key|s,θ).

Selection and conditional-correctness are separate softmaxes — not a joint
SCRM-h-style softmax with an information-weight patch.

key ∈ {h, r} with r = 2h − s.  Shared monotone ladder K_key; per-s scale c_s≥0.
Within each s, the smallest feasible key is the reference (gain 0 in the
conditional softmax); other keys are identified relative to that anchor.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import logsumexp

from estimators.ar_em_protocol import AR_INCREMENT_INIT
from estimators.scrm_h.reparam_ar import (
    embed_monotone_sumzero,
    extract_deltas,
    init_monotone_sumzero_channel,
    jacobian_monotone_sumzero,
)
from estimators.scrm_h.reparam import FreeMap
from estimators.scrm_h.spec import DesignBundle, ItemModelSpec, SpecMeta, response_state_counts
from estimators.scrm_r.reparam_within import build_b_sumzero_map, build_within_groups


@dataclass
class SCRM_hfFreeMap:
    """u = [u_d, u_A, u_tau_blocks, u_C, u_c_free] → β = [d | A | tau | C | c]."""

    n_full: int
    d_map: FreeMap
    d_slice: slice
    A_slice: slice
    tau_slice: slice
    C_slice: slice
    c_slice: slice
    n_a: int
    n_c: int
    groups: Tuple
    c_free_mask: np.ndarray  # over s_levels index
    Ja: np.ndarray
    Jc: np.ndarray

    @property
    def n_free(self) -> int:
        n = int(self.d_map.free_idx.size) + max(self.n_a - 1, 0) + max(self.n_c - 1, 0)
        for g in self.groups:
            n += max(int(g.state_idx.size) - 1, 0)
        n += int(self.c_free_mask.sum())
        return n

    @property
    def free_idx(self) -> np.ndarray:
        return np.arange(self.n_free, dtype=np.int64)

    def _split(self, u: np.ndarray):
        u = np.asarray(u, dtype=np.float64).ravel()
        nd = int(self.d_map.free_idx.size)
        na = max(self.n_a - 1, 0)
        o = 0
        u_d = u[o : o + nd]
        o += nd
        u_A = u[o : o + na]
        o += na
        tau_parts = []
        for g in self.groups:
            ninc = max(int(g.state_idx.size) - 1, 0)
            tau_parts.append(u[o : o + ninc])
            o += ninc
        nc = max(self.n_c - 1, 0)
        u_C = u[o : o + nc]
        o += nc
        nf = int(self.c_free_mask.sum())
        u_c = u[o : o + nf]
        return u_d, u_A, tau_parts, u_C, u_c

    def embed(self, u: np.ndarray) -> np.ndarray:
        u_d, u_A, tau_parts, u_C, u_c = self._split(u)
        beta = np.zeros(self.n_full, dtype=np.float64)
        beta[self.d_slice] = self.d_map.embed(u_d)
        if self.n_a > 0:
            beta[self.A_slice] = embed_monotone_sumzero(u_A)
        tau = np.zeros(self.tau_slice.stop - self.tau_slice.start, dtype=np.float64)
        for g, up in zip(self.groups, tau_parts):
            m = int(g.state_idx.size)
            if m < 2:
                continue
            t = np.zeros(m, dtype=np.float64)
            t[: m - 1] = up
            t[m - 1] = -float(up.sum())
            tau[g.state_idx] = t
        beta[self.tau_slice] = tau
        if self.n_c > 0:
            beta[self.C_slice] = embed_monotone_sumzero(u_C)
        c = np.zeros(self.c_slice.stop - self.c_slice.start, dtype=np.float64)
        c[self.c_free_mask] = np.maximum(u_c, 0.0)
        beta[self.c_slice] = c
        return beta

    def extract(self, beta: np.ndarray) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64).ravel()
        parts = [self.d_map.extract(beta[self.d_slice])]
        if self.n_a > 0:
            parts.append(extract_deltas(beta[self.A_slice]))
        tau = beta[self.tau_slice]
        for g in self.groups:
            m = int(g.state_idx.size)
            if m >= 2:
                parts.append(tau[g.state_idx][: m - 1].copy())
        if self.n_c > 0:
            parts.append(extract_deltas(beta[self.C_slice]))
        parts.append(beta[self.c_slice][self.c_free_mask].copy())
        return np.concatenate(parts)

    def chain_grad(self, g_full: np.ndarray, u: np.ndarray | None = None) -> np.ndarray:
        del u
        g = np.asarray(g_full, dtype=np.float64).ravel()
        out = [self.d_map.chain_grad(g[self.d_slice])]
        if self.n_a > 1:
            out.append(self.Ja.T @ g[self.A_slice])
        g_tau = g[self.tau_slice]
        for gblk in self.groups:
            m = int(gblk.state_idx.size)
            if m < 2:
                continue
            gt = g_tau[gblk.state_idx]
            out.append(gt[: m - 1] - gt[m - 1])
        if self.n_c > 1:
            out.append(self.Jc.T @ g[self.C_slice])
        out.append(g[self.c_slice][self.c_free_mask].copy())
        return np.concatenate(out)


def free_bounds_l2f(fmap: SCRM_hfFreeMap) -> List[Tuple[float | None, float | None]]:
    nd = int(fmap.d_map.free_idx.size)
    na = max(fmap.n_a - 1, 0)
    n_tau = sum(max(int(g.state_idx.size) - 1, 0) for g in fmap.groups)
    nc = max(fmap.n_c - 1, 0)
    nf = int(fmap.c_free_mask.sum())
    lo = (0.0, None)
    return (
        [(None, None)] * nd
        + [lo] * na
        + [(None, None)] * n_tau
        + [lo] * nc
        + [lo] * nf
    )


class SCRM_hfSpec(ItemModelSpec):
    """
    P(s,key|γ,θ) = P(s|γ) P(key|s,θ),  key ∈ {h, r}.

    P(s|γ) ∝ exp(d_s + A_s γ),  A monotone sum-zero
    P(key|s,θ) ∝ exp(τ_{s,key} + c_s K_key θ) on feasible set for s;
      K monotone sum-zero (named C_h or R_r), c_s≥0.
    Within each s: τ and B=c_s K are identified relative to the smallest
    feasible key (reference gain 0); singletons force c_s≡0.
    """

    name = "SCRM-hf"

    def __init__(
        self,
        m: int,
        n: int,
        states: Sequence[Tuple[int, int]],
        *,
        key_mode: str = "h",
    ):
        key_mode = str(key_mode).lower()
        if key_mode not in ("h", "r"):
            raise ValueError("key_mode must be 'h' or 'r'")
        self.key_mode = key_mode
        model_name = "SCRM-hf" if key_mode == "h" else "SCRM-hfr"
        meta = SpecMeta(name=model_name, m=m, n=n, states=states)
        self.name = model_name
        self.m = m
        self.n = n
        self.states = list(states)
        self.S = meta.S
        self.s_vals = meta.s_vals
        self.h_vals = meta.h_vals
        self.r_vals = (2 * self.h_vals - self.s_vals).astype(np.int64)

        self.s_levels = np.arange(1, self.n + 1, dtype=np.int64)
        self.s_index = (self.s_vals - 1).astype(np.int64)  # 0..n-1
        if key_mode == "h":
            self.key_vals = self.h_vals.astype(np.int64)
            self.key_levels = np.arange(0, self.m + 1, dtype=np.int64)
        else:
            self.key_vals = self.r_vals
            self.key_levels = np.unique(self.r_vals)
        self.key_index = np.searchsorted(self.key_levels, self.key_vals).astype(np.int64)
        # back-compat aliases
        self.h_levels = (
            self.key_levels if key_mode == "h" else np.arange(0, self.m + 1, dtype=np.int64)
        )
        self.h_index = self.h_vals.astype(np.int64)

        self.groups = build_within_groups(self.s_vals, self.key_vals)
        # c_s free only if group has ≥2 states
        self.c_free_mask = np.zeros(self.n, dtype=bool)
        for g in self.groups:
            if g.state_idx.size >= 2:
                self.c_free_mask[int(g.s) - 1] = True

        self.n_d = self.n
        self.n_a = self.n
        self.n_tau = self.S
        self.n_C = int(self.key_levels.shape[0])
        self.n_c = self.n
        self.n_params = self.n_d + self.n_a + self.n_tau + self.n_C + self.n_c

        self.d_slice = slice(0, self.n_d)
        self.A_slice = slice(self.n_d, self.n_d + self.n_a)
        self.tau_slice = slice(self.n_d + self.n_a, self.n_d + self.n_a + self.n_tau)
        self.C_slice = slice(
            self.n_d + self.n_a + self.n_tau,
            self.n_d + self.n_a + self.n_tau + self.n_C,
        )
        self.K_slice = self.C_slice
        self.c_slice = slice(self.n_d + self.n_a + self.n_tau + self.n_C, self.n_params)

        key_prefix = "C_h" if key_mode == "h" else "R_r"
        self.param_names = (
            [f"d_s{s}" for s in range(1, self.n + 1)]
            + [f"A_s{s}" for s in range(1, self.n + 1)]
            + [f"tau_{s}-{k}" for s, k in zip(self.s_vals.tolist(), self.key_vals.tolist())]
            + [f"{key_prefix}{int(k)}" for k in self.key_levels]
            + [f"c_s{s}" for s in range(1, self.n + 1)]
        )
        self.design_depends_on_beta = True

        # group state indices by s for fast Z_key|s
        self._group_by_sidx = []
        for s in range(1, self.n + 1):
            self._group_by_sidx.append(np.flatnonzero(self.s_vals == s).astype(np.int64))

    def build_freemap(self):
        return SCRM_hfFreeMap(
            n_full=self.n_params,
            d_map=build_b_sumzero_map(self.n_d),
            d_slice=self.d_slice,
            A_slice=self.A_slice,
            tau_slice=self.tau_slice,
            C_slice=self.C_slice,
            c_slice=self.c_slice,
            n_a=self.n_a,
            n_c=self.n_C,
            groups=self.groups,
            c_free_mask=self.c_free_mask,
            Ja=jacobian_monotone_sumzero(self.n_a) if self.n_a >= 2 else np.zeros((0, 0)),
            Jc=jacobian_monotone_sumzero(self.n_C) if self.n_C >= 2 else np.zeros((0, 0)),
        )

    def free_bounds(self):
        return free_bounds_l2f(self.build_freemap())

    def n_free(self) -> int:
        return self.build_freemap().n_free

    def bounds(self) -> List[Tuple[Optional[float], Optional[float]]]:
        b: List[Tuple[Optional[float], Optional[float]]] = [(None, None)] * self.n_params
        for i in range(self.n_c):
            if self.c_free_mask[i]:
                b[self.c_slice.start + i] = (0.0, None)
            else:
                b[self.c_slice.start + i] = (0.0, 0.0)
        return b

    def constraints(self) -> List[Dict[str, Any]]:
        return []

    def init_param(self, response: np.ndarray, kickoff_point: float = 0.01) -> np.ndarray:
        counts = response_state_counts(self.S, response)
        # empirical s frequencies for d
        s_counts = np.zeros(self.n, dtype=np.float64)
        for j, s in enumerate(self.s_vals):
            s_counts[int(s) - 1] += counts[j]
        s_counts = np.maximum(s_counts, 1e-6)
        d = np.log(s_counts) - np.log(s_counts).mean()
        beta = np.zeros(self.n_params, dtype=np.float64)
        beta[self.d_slice] = d
        if self.n_a >= 2:
            beta[self.A_slice] = init_monotone_sumzero_channel(self.n_a, AR_INCREMENT_INIT)
        # tau from within-s centered log counts
        for g in self.groups:
            idx = g.state_idx
            if idx.size < 2:
                continue
            cc = np.maximum(counts[idx], 1e-6)
            t = np.log(cc) - np.log(cc).mean()
            beta[self.tau_slice.start + idx] = t * kickoff_point
        if self.n_C >= 2:
            beta[self.C_slice] = init_monotone_sumzero_channel(self.n_C, AR_INCREMENT_INIT)
        beta[self.c_slice] = np.where(self.c_free_mask, AR_INCREMENT_INIT, 0.0)
        return beta

    def _unpack(self, beta: np.ndarray):
        beta = np.asarray(beta, dtype=np.float64)
        d = beta[self.d_slice]
        A = beta[self.A_slice]
        tau = beta[self.tau_slice]
        C = beta[self.C_slice]
        c = beta[self.c_slice]
        return d, A, tau, C, c

    def eta_and_jac(
        self, th0: np.ndarray, th1: np.ndarray, beta: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        eta_{k,u} = log P(s_u|γ_k) + log P(h_u|s_u,θ_k)
                  = lin - log Z_s(γ_k) - log Z_{h|s}(θ_k)
        so that softmax(eta) = factorized joint.
        """
        d, A, tau, C, cvec = self._unpack(beta)
        K = int(th0.shape[0])
        S = self.S
        R = self.n_params
        eta = np.zeros((K, S), dtype=np.float64)
        jac = np.zeros((K, S, R), dtype=np.float64)

        # selection logits over s=1..n
        # sel[k, s_idx] = d[s] + A[s]*γ
        sel = d[None, :] + th0[:, None] * A[None, :]  # (K, n)
        logZ_s = logsumexp(sel, axis=1)  # (K,)
        p_s = np.exp(sel - logZ_s[:, None])  # (K, n)

        # conditional logits per state
        # cond[k,j] = tau[j] + c[s]*K[key]*θ
        # Within each s, only key-relative gains matter; min-key is the
        # reference (gain 0 after within-s centering of the ladder).
        c_of_state = cvec[self.s_index]  # (S,)
        C_of_state = C[self.key_index]  # (S,)
        slope = c_of_state * C_of_state  # (S,)
        # pin min-key gain to 0 within each s (equivalent for softmax, clearer ID)
        slope_pin = slope.copy()
        for idx in self._group_by_sidx:
            if idx.size == 0:
                continue
            keys = self.key_vals[idx]
            jmin = int(idx[int(np.argmin(keys))])
            slope_pin[idx] = slope[idx] - slope[jmin]
        slope = slope_pin
        cond = tau[None, :] + th1[:, None] * slope[None, :]  # (K, S)

        # logZ_h|s and p(h|s) per group
        logZ_hs = np.zeros((K, self.n), dtype=np.float64)
        # store softmax probs aligned to states
        p_hs = np.zeros((K, S), dtype=np.float64)
        for s_idx, idx in enumerate(self._group_by_sidx):
            if idx.size == 0:
                logZ_hs[:, s_idx] = 0.0
                continue
            block = cond[:, idx]
            lz = logsumexp(block, axis=1)
            logZ_hs[:, s_idx] = lz
            p_hs[:, idx] = np.exp(block - lz[:, None])

        s_idx_u = self.s_index  # (S,)
        eta[:, :] = (
            d[s_idx_u][None, :]
            + th0[:, None] * A[s_idx_u][None, :]
            + tau[None, :]
            + th1[:, None] * slope[None, :]
            - logZ_s[:, None]
            - logZ_hs[:, s_idx_u]
        )

        # --- jacobians ---
        # ∂eta_u/∂d_t = 1_{s(u)=t} - p_s(t)
        for t in range(self.n):
            jac[:, :, self.d_slice.start + t] = (s_idx_u == t).astype(np.float64)[None, :] - p_s[:, t][:, None]

        # ∂eta_u/∂A_t : through lin and logZ_s
        # lin contributes 1_{s=t} γ; -logZ contributes -p_s(t)*γ
        for t in range(self.n):
            jac[:, :, self.A_slice.start + t] = th0[:, None] * (
                (s_idx_u == t).astype(np.float64)[None, :] - p_s[:, t][:, None]
            )

        # ∂eta_u/∂tau_v
        # lin: 1_{u=v}; -logZ_hs: -p_hs(v) if same s, else 0
        for v in range(S):
            s_v = int(s_idx_u[v])
            same = (s_idx_u == s_v).astype(np.float64)  # (S,)
            # δ_{uv} - p_hs[v] * 1_{same s}
            jac[:, :, self.tau_slice.start + v] = np.eye(S)[v][None, :] - p_hs[:, v][:, None] * same[None, :]

        # ∂eta_u/∂K_k  (after within-s min-key pin)
        # raw slope = c_s K_key; pinned = raw - raw(min key in s)
        for k in range(self.n_C):
            d_raw = c_of_state * (self.key_index == k).astype(np.float64)  # (S,)
            d_slope = np.zeros(S, dtype=np.float64)
            for idx in self._group_by_sidx:
                if idx.size == 0:
                    continue
                keys = self.key_vals[idx]
                jmin = int(idx[int(np.argmin(keys))])
                d_slope[idx] = d_raw[idx] - d_raw[jmin]
            e_ds = np.zeros((K, S), dtype=np.float64)
            for s_idx, idx in enumerate(self._group_by_sidx):
                if idx.size == 0:
                    continue
                ed = np.sum(p_hs[:, idx] * d_slope[idx][None, :], axis=1)
                e_ds[:, idx] = ed[:, None]
            jac[:, :, self.C_slice.start + k] = th1[:, None] * (d_slope[None, :] - e_ds)

        # ∂eta_u/∂c_t
        for t in range(self.n):
            d_raw = ((s_idx_u == t).astype(np.float64)) * C_of_state  # (S,)
            d_slope = np.zeros(S, dtype=np.float64)
            idx = self._group_by_sidx[t]
            if idx.size:
                keys = self.key_vals[idx]
                jmin = int(idx[int(np.argmin(keys))])
                d_slope[idx] = d_raw[idx] - d_raw[jmin]
            e_ds = np.zeros((K, S), dtype=np.float64)
            if idx.size:
                ed = np.sum(p_hs[:, idx] * d_slope[idx][None, :], axis=1)
                e_ds[:, idx] = ed[:, None]
            jac[:, :, self.c_slice.start + t] = th1[:, None] * (d_slope[None, :] - e_ds)

        return np.clip(eta, -75.0, 75.0), jac

    def build_design(
        self,
        th0: np.ndarray,
        th1: np.ndarray,
        beta: Optional[np.ndarray] = None,
    ) -> DesignBundle:
        """Linearized design at current β (M-step uses eta_and_jac)."""
        if beta is None:
            beta = np.zeros(self.n_params, dtype=np.float64)
        eta, jac = self.eta_and_jac(th0, th1, beta)
        # offset so that offset + Xβ ≈ eta at current β (for diagnostics)
        # use jac as X, offset = eta - Xβ
        X = jac
        offset = eta - np.einsum("ksr,r->ks", X, beta, optimize=True)
        return DesignBundle(X=X, offset=offset)

    def channel_curves(self, beta: np.ndarray) -> Dict[str, Any]:
        d, A, tau, C, cvec = self._unpack(beta)
        rows = []
        for j, (s, h) in enumerate(self.states):
            ki = int(self.key_index[j])
            raw_B = float(cvec[int(s) - 1] * C[ki])
            rows.append(
                {
                    "s": int(s),
                    "h": int(h),
                    "key": int(self.key_vals[j]),
                    "d_s": float(d[int(s) - 1]),
                    "A_s": float(A[int(s) - 1]),
                    "tau": float(tau[j]),
                    "K": float(C[ki]),
                    "c_s": float(cvec[int(s) - 1]),
                    "B_raw": raw_B,
                }
            )
        groups = []
        for g in self.groups:
            idx = g.state_idx
            keys = self.key_vals[idx]
            ki = self.key_index[idx]
            raw_B = cvec[int(g.s) - 1] * C[ki]
            B_pin = raw_B - float(raw_B[int(np.argmin(keys))])
            groups.append(
                {
                    "s": g.s,
                    "key": keys.tolist(),
                    "h": self.h_vals[idx].tolist() if self.key_mode == "h" else keys.tolist(),
                    "c_s": float(cvec[int(g.s) - 1]),
                    "B": B_pin.tolist(),
                    "B_raw": raw_B.tolist(),
                    "tau": tau[idx].tolist(),
                }
            )
        out = {
            "key_mode": self.key_mode,
            "s_grid": np.arange(1, self.n + 1),
            "d_s": d.copy(),
            "A_s": A.copy(),
            "key_grid": self.key_levels.copy(),
            "K": C.copy(),
            "c_s": cvec.copy(),
            "c_free_mask": self.c_free_mask.copy(),
            "state_table": rows,
            "groups": groups,
        }
        if self.key_mode == "h":
            out["h_grid"] = self.key_levels.copy()
            out["C_h"] = C.copy()
        else:
            out["r_grid"] = self.key_levels.copy()
            out["R_r"] = C.copy()
        return out


def make_l2f_specs(
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    *,
    key_mode: str = "h",
) -> List[SCRM_hfSpec]:
    return [
        SCRM_hfSpec(int(m_design[i]), int(n_design[i]), state_design[i], key_mode=key_mode)
        for i in range(len(m_design))
    ]
