"""SCF computation under explicit control of the latent correlation rho.

The SCRM used here is the (s, r) parameterisation

    eta_u = b_u + A_s * phi + R_r * theta ,      r = 2h - s
    A_s   = sum_{j<s} a_j          (sum_j a_j = 0, so A_n = 0)
    R_r   = sum_{l<=r} rho_l       (rho at the smallest r fixed at 0)

with a softmax over the feasible states u = (s, h).

The Subcategory Characteristic Functions are, by definition of the manuscript,

    S_s(phi) = int_theta [ sum_u s_u p_u(phi, theta) ] f(theta | phi) d theta
    S_r(th)  = int_phi   [ sum_u r_u p_u(phi, theta) ] f(phi | theta) d phi

with f(theta|phi) = N(rho*phi, 1 - rho^2) and f(phi|theta) = N(rho*theta, 1 - rho^2).
So rho enters only through the conditional distribution of the integrated-out
dimension. Substituting theta = rho*phi + sqrt(1-rho^2)*z gives an exact
Gauss-Hermite evaluation with the quadrature weights of a standard normal.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

# ----------------------------------------------------------------------------
# Gauss-Hermite nodes for a standard normal (probabilists' weights)
# ----------------------------------------------------------------------------
_GH_N = 61
_x, _w = np.polynomial.hermite_e.hermegauss(_GH_N)
GH_X = _x
GH_W = _w / _w.sum()


@dataclass
class ItemParams:
    """Fitted item parameters of one SCRM item, unpacked from the stored vector."""

    item: int
    states: List[Tuple[int, int]]      # (s, h) pairs, in the stored order
    b: np.ndarray                      # length S
    a: np.ndarray                      # length n
    rho_r: np.ndarray                  # length M_r, ordered by r level
    r_levels: np.ndarray
    m: int
    n: int
    a_fix_first: bool = True

    @property
    def s_vals(self) -> np.ndarray:
        return np.array([s for s, _ in self.states], dtype=float)

    @property
    def h_vals(self) -> np.ndarray:
        return np.array([h for _, h in self.states], dtype=float)

    @property
    def r_vals(self) -> np.ndarray:
        return 2.0 * self.h_vals - self.s_vals

    @property
    def r_index(self) -> np.ndarray:
        return np.searchsorted(self.r_levels, self.r_vals)

    def loadings(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (A_u, R_u) for every state."""
        a = self.a.copy()
        if self.a_fix_first:
            a[0] = 0.0
        A_u = np.cumsum(a)[self.s_vals.astype(int) - 1]
        rr = self.rho_r.copy()
        R_u = np.cumsum(rr)[self.r_index]
        return A_u, R_u


def unpack_params(vec: Sequence[float], states: Sequence[Sequence[int]], n: int,
                  a_fix_first: bool = False) -> ItemParams:
    vec = np.asarray(vec, dtype=float)
    states = [(int(s), int(h)) for s, h in states]
    S = len(states)
    r_vals = np.array([2 * h - s for s, h in states], dtype=int)
    r_levels = np.unique(r_vals)
    M_r = r_levels.size
    if vec.size != S + n + M_r:
        raise ValueError(f"param vector length {vec.size} != S+n+M_r={S + n + M_r}")
    return ItemParams(
        item=-1,
        states=states,
        b=vec[:S].copy(),
        a=vec[S:S + n].copy(),
        rho_r=vec[S + n:].copy(),
        r_levels=r_levels,
        m=int(max(h for _, h in states)),
        n=int(n),
        a_fix_first=a_fix_first,
    )


def state_probs(ip: ItemParams, phi: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """p_u(phi, theta) with broadcasting: phi, theta shape (K,) -> (K, S)."""
    A_u, R_u = ip.loadings()
    eta = ip.b[None, :] + phi[:, None] * A_u[None, :] + theta[:, None] * R_u[None, :]
    eta = eta - eta.max(axis=1, keepdims=True)
    p = np.exp(eta)
    return p / p.sum(axis=1, keepdims=True)


def scf_s(ip: ItemParams, phi: np.ndarray, rho: float) -> np.ndarray:
    """S_s(phi) evaluated under a given latent correlation rho."""
    s_u = ip.s_vals
    out = np.zeros(phi.shape[0])
    sc = np.sqrt(max(1.0 - rho ** 2, 0.0))
    for x, w in zip(GH_X, GH_W):
        theta = rho * phi + sc * x
        out += w * (state_probs(ip, phi, theta) @ s_u)
    return out


def scf_r(ip: ItemParams, theta: np.ndarray, rho: float) -> np.ndarray:
    """S_r(theta) evaluated under a given latent correlation rho."""
    r_u = ip.r_vals
    out = np.zeros(theta.shape[0])
    sc = np.sqrt(max(1.0 - rho ** 2, 0.0))
    for x, w in zip(GH_X, GH_W):
        phi = rho * theta + sc * x
        out += w * (state_probs(ip, phi, theta) @ r_u)
    return out


def scf_s_mean_shift_only(ip: ItemParams, phi: np.ndarray, rho: float) -> np.ndarray:
    """S_s with theta ~ N(rho*phi, 1): conditional mean shift, variance untouched."""
    s_u = ip.s_vals
    out = np.zeros(phi.shape[0])
    for x, w in zip(GH_X, GH_W):
        theta = rho * phi + x
        out += w * (state_probs(ip, phi, theta) @ s_u)
    return out


def marginal_state_probs(ip: ItemParams, rho: float) -> np.ndarray:
    """Model-implied marginal P(u) integrating (phi, theta) over the bivariate prior."""
    acc = np.zeros(len(ip.states))
    for x, w in zip(GH_X, GH_W):
        for y, v in zip(GH_X, GH_W):
            phi = np.array([x])
            theta = np.array([y])
            acc += (w * v) * state_probs(ip, phi, theta)[0]
    return acc


# ----------------------------------------------------------------------------
# loading of the stored empirical fits
# ----------------------------------------------------------------------------
def load_truth(unit: int, root: str = "new-results/Empirical_rerun") -> Dict:
    j = json.load(open(f"{root}/data/empirical/truth_Unit{unit}.json"))
    z = np.load(f"{root}/data/empirical/truth_Unit{unit}.npz", allow_pickle=True)
    return {"meta": j, "npz": z}


def build_items(unit: int, root: str = "new-results/Empirical_rerun",
                a_fix_first: bool = False) -> List[ItemParams]:
    d = load_truth(unit, root)
    meta = d["meta"]
    out = []
    for k in range(int(meta["N"])):
        vec = d["npz"][f"SCRM__item_{k}"]
        ip = unpack_params(vec, meta["state_design"][k], int(meta["n_design"][k]),
                           a_fix_first=a_fix_first)
        ip.item = k
        out.append(ip)
    return out


def load_responses(unit: int, root: str = "new-results/Sim4_rerun") -> np.ndarray:
    import csv
    path = f"{root}/data/empirical/Unit{unit}/response_category_scrm_scrm-h_nrm.csv"
    with open(path) as fh:
        r = list(csv.reader(fh))
    return np.array([[int(v) for v in row] for row in r[1:]], dtype=int)
