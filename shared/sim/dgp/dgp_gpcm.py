"""
PM-GPCM DGP + bridge to combinatorial (s,h) for SCRM-r fitting.

True generative model is unidimensional GPCM on Plus/Minus scores.
For SCRM-r (needs (s,h)), we bridge: given PM score x, sample uniformly among
feasible states with max(2h-s,0)=x. Documented limitation in README.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from sim.score_trad import score_PM


def _gpcm_category_probs(theta: float, a: float, d: np.ndarray) -> np.ndarray:
    """
    Muraki GPCM (mirt 'gpcm' style): K categories 0..K-1.
    d has length K (intercepts); category 0 is reference in exponential form:
      η_k = a*θ + d_k,  P_k ∝ exp(η_0+...+η_k) cumulative style.

    We use the standard graded/GPCM softmax on cumulative scores:
      z_k = k * a * θ + sum_{v=1}^k d_v   for k=0..K-1 with d_0≡0 convention
    Here `d` are step difficulties length K-1 (between categories).
    """
    K = int(d.shape[0]) + 1
    # category scores 0..K-1
    eta = np.zeros(K, dtype=np.float64)
    for k in range(1, K):
        eta[k] = eta[k - 1] + a * (theta - d[k - 1])
    eta = eta - eta.max()
    e = np.exp(eta)
    return e / e.sum()


def draw_gpcm_item(K: int, rng: np.random.Generator) -> Tuple[float, np.ndarray]:
    """a > 0, K-1 ordered-ish thresholds."""
    a = float(rng.uniform(0.5, 1.8))
    # spread thresholds on [-2, 2]
    raw = np.sort(rng.normal(0.0, 1.0, size=K - 1))
    # recenter
    d = raw - raw.mean()
    return a, d


def pm_max_score(m: int, n: int) -> int:
    """Max Plus/Minus = max(2h-s) over feasible states = m (when s=h=m)."""
    return int(m)


def feasible_by_pm(
    states: Sequence[Tuple[int, int]],
) -> Dict[int, List[int]]:
    """Map PM score x -> list of state indices with that score."""
    buckets: Dict[int, List[int]] = {}
    for j, (s, h) in enumerate(states):
        x = int(max(2 * h - s, 0))
        buckets.setdefault(x, []).append(j)
    return buckets


def simulate_pm_gpcm_bridge(
    P: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    seed: int,
) -> Dict:
    """
    1) Draw θ ~ N(0,1)
    2) For each item, GPCM on categories {0,...,m} (= PM range for m=2,n=4 → 0..2)
    3) Bridge: given PM category x, sample (s,h) uniform among states with that PM
    4) Also store true PM matrix for GPCM refit
    """
    rng = np.random.default_rng(seed)
    N = len(m_design)
    theta = rng.normal(0.0, 1.0, size=P)
    # γ not in DGP — store zeros (for false-separation diagnostics)
    gamma = np.zeros(P, dtype=np.float64)

    item_a = []
    item_d = []
    pm_scores = np.zeros((P, N), dtype=np.int64)
    response_index = np.zeros((P, N), dtype=np.int64)
    buckets_list = []

    for i in range(N):
        m_i, n_i = int(m_design[i]), int(n_design[i])
        K = pm_max_score(m_i, n_i) + 1  # 0..m
        a, d = draw_gpcm_item(K, rng)
        item_a.append(a)
        item_d.append(d)
        buckets = feasible_by_pm(state_design[i])
        buckets_list.append(buckets)
        # ensure every category that GPCM can emit has at least one state
        for x in range(K):
            if x not in buckets or len(buckets[x]) == 0:
                # fallback: nearest available score
                avail = sorted(buckets.keys())
                nearest = min(avail, key=lambda t: abs(t - x))
                buckets[x] = list(buckets[nearest])

        for j in range(P):
            pk = _gpcm_category_probs(float(theta[j]), a, d)
            x = int(rng.choice(K, p=pk))
            pm_scores[j, i] = x
            choices = buckets[x]
            response_index[j, i] = int(rng.choice(choices))

    # sanity: bridged PM matches
    from sim.score_trad import state_to_sh

    s, h = state_to_sh(response_index, state_design)
    pm_check = score_PM(s, h)
    assert np.all(pm_check == pm_scores), "bridge PM mismatch"

    return {
        "P": P,
        "N": N,
        "m_design": list(m_design),
        "n_design": list(n_design),
        "state_design": list(state_design),
        "theta": theta,
        "gamma": gamma,
        "rho": 0.0,
        "response_index": response_index,
        "pm_scores": pm_scores,
        "item_a": item_a,
        "item_d": item_d,
        "seed": seed,
        "dgp": "PM_GPCM_bridge",
        "note": "SCRM-r sees bridged (s,h); true trait is unidimensional θ only",
    }
