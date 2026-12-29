"""Zhou & Guo (2026) Multiple Response Model (MRM) — MML-EM.

Observation: option binary vector x ∈ {0,1}^n (n=4 here), full 2^n RC support
including the empty pattern (η=0).

Option attractiveness: h'_o = a_o θ + d_o
RC attractiveness: η_x = Σ_o x_o h'_o = (x·a) θ + (x·d)

P(x|θ) = softmax_x η_x   (Zhou & Guo Eqs. 1–4)

Person prior: θ ~ N(0,1). Empty RC anchors the intercepts.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def all_patterns(n_opt: int = 4) -> np.ndarray:
    """(2^n, n) binary patterns, row 0 = empty."""
    n_pat = 1 << n_opt
    Z = np.zeros((n_pat, n_opt), dtype=np.float64)
    for x in range(n_pat):
        for o in range(n_opt):
            if (x >> o) & 1:
                Z[x, o] = 1.0
    return Z


def pattern_index(y: np.ndarray) -> np.ndarray:
    """Map (P,n) binary marks → pattern indices in 0..2^n-1."""
    y = np.asarray(y, dtype=np.int64)
    n = y.shape[-1]
    idx = np.zeros(y.shape[0], dtype=np.int64)
    for o in range(n):
        idx |= (y[:, o].astype(np.int64) << o)
    return idx


def ghnodes_1d(K: int = 21) -> Tuple[np.ndarray, np.ndarray]:
    """Gauss–Hermite nodes/weights for N(0,1): ∫ f(θ) φ(θ)dθ ≈ Σ w f(x)."""
    x, w = np.polynomial.hermite.hermgauss(K)
    # hermgauss: ∫ e^{-t^2} g(t) dt; θ=√2 t, φ(θ)dθ ↔
    theta = x * np.sqrt(2.0)
    wt = w / np.sqrt(np.pi)
    return theta.astype(np.float64), wt.astype(np.float64)


def eta_patterns(a: np.ndarray, d: np.ndarray, theta: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """η[q, x] for quadrature nodes q and patterns x."""
    # (x·a) θ + (x·d)
    slope = Z @ a  # (n_pat,)
    inter = Z @ d
    return np.outer(theta, slope) + inter[None, :]  # (K, n_pat)


def log_probs(a: np.ndarray, d: np.ndarray, theta: np.ndarray, Z: np.ndarray) -> np.ndarray:
    eta = eta_patterns(a, d, theta, Z)
    return eta - logsumexp(eta, axis=1, keepdims=True)


def item_nll_expected(
    ad: np.ndarray,
    *,
    post_w: np.ndarray,
    resp_idx: np.ndarray,
    theta: np.ndarray,
    Z: np.ndarray,
) -> float:
    """Expected complete-data NLL for one item (sum over persons & quad)."""
    n_opt = Z.shape[1]
    a = ad[:n_opt]
    d = ad[n_opt:]
    lp = log_probs(a, d, theta, Z)  # (K, n_pat)
    # post_w: (P, K); resp_idx: (P,)
    ll = np.sum(post_w * lp[:, resp_idx].T)
    return float(-ll)


def item_grad_expected(
    ad: np.ndarray,
    *,
    post_w: np.ndarray,
    resp_idx: np.ndarray,
    theta: np.ndarray,
    Z: np.ndarray,
) -> np.ndarray:
    n_opt = Z.shape[1]
    a = ad[:n_opt]
    d = ad[n_opt:]
    lp = log_probs(a, d, theta, Z)
    p = np.exp(lp)  # (K, n_pat)
    # E[Z|θ_q] = p @ Z
    ez = p @ Z  # (K, n_opt)
    # observed Z for each person
    Zo = Z[resp_idx]  # (P, n_opt)
    # residual r_{iq,o} = Z_{i o} - ez_{q o}
    # ∂ll/∂a_o = Σ_{i,q} w_{iq} θ_q (Z_{io} - ez_{qo})
    # ∂ll/∂d_o = Σ_{i,q} w_{iq} (Z_{io} - ez_{qo})
    # post_w (P,K)
    # for each o: sum_i sum_q w_iq * theta_q * (Zo[i,o] - ez[q,o])
    diff = Zo[:, None, :] - ez[None, :, :]  # (P, K, n_opt)
    w = post_w[:, :, None]  # (P,K,1)
    g_a = np.sum(w * theta[None, :, None] * diff, axis=(0, 1))
    g_d = np.sum(w * diff, axis=(0, 1))
    return -np.concatenate([g_a, g_d])


def e_step(
    params: List[Tuple[np.ndarray, np.ndarray]],
    resp_idx: np.ndarray,
    theta: np.ndarray,
    wt: np.ndarray,
    Z: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Posterior weights (P,K), EAP θ, marginal LL."""
    P, N = resp_idx.shape
    K = theta.size
    log_lik = np.zeros((P, K), dtype=np.float64)
    for j, (a, d) in enumerate(params):
        lp = log_probs(a, d, theta, Z)  # (K, n_pat)
        log_lik += lp[:, resp_idx[:, j]].T
    log_post = log_lik + np.log(wt)[None, :]
    lse = logsumexp(log_post, axis=1)
    post = np.exp(log_post - lse[:, None])
    eap = post @ theta
    mml = float(np.sum(lse))
    return post, eap, mml


def init_params_from_keys(keys: str, n_opt: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    OPTS = "ABCD"
    a = np.zeros(n_opt)
    d = np.zeros(n_opt)
    for o, opt in enumerate(OPTS[:n_opt]):
        if opt in keys:
            a[o] = 0.8
            d[o] = 0.2
        else:
            a[o] = -0.8
            d[o] = -0.2
    return a, d


def fit_mrm(
    Y: np.ndarray,
    keys_list: Sequence[str],
    *,
    K: int = 21,
    max_em: int = 80,
    tol: float = 1e-5,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Y : (P, N, n_opt) option binary
    keys_list : length N, supplied by the authorized analyst
    """
    Y = np.asarray(Y, dtype=np.int64)
    P, N, n_opt = Y.shape
    Z = all_patterns(n_opt)
    resp_idx = np.column_stack([pattern_index(Y[:, j, :]) for j in range(N)])
    theta, wt = ghnodes_1d(K)

    params: List[Tuple[np.ndarray, np.ndarray]] = [
        init_params_from_keys(keys_list[j], n_opt) for j in range(N)
    ]

    mml_prev = -np.inf
    history = []
    for it in range(max_em):
        post, eap, mml = e_step(params, resp_idx, theta, wt, Z)
        # M-step per item
        for j in range(N):
            a0, d0 = params[j]
            ad0 = np.concatenate([a0, d0])

            def nll(ad, j=j):
                return item_nll_expected(
                    ad, post_w=post, resp_idx=resp_idx[:, j], theta=theta, Z=Z
                )

            def jac(ad, j=j):
                return item_grad_expected(
                    ad, post_w=post, resp_idx=resp_idx[:, j], theta=theta, Z=Z
                )

            opt = minimize(
                nll,
                ad0,
                jac=jac,
                method="L-BFGS-B",
                options={"maxiter": 60, "ftol": 1e-10},
            )
            ad = opt.x
            params[j] = (ad[:n_opt].copy(), ad[n_opt:].copy())

        history.append(mml)
        if verbose:
            print(f"  EM {it:02d} MML={mml:.4f}", flush=True)
        if it > 0 and abs(mml - mml_prev) < tol * (1.0 + abs(mml_prev)):
            break
        mml_prev = mml

    post, eap, mml = e_step(params, resp_idx, theta, wt, Z)
    # polarity: mean slope on keys should be > mean on distractors
    key_a = []
    dist_a = []
    OPTS = "ABCD"
    for j, (a, d) in enumerate(params):
        for o, opt in enumerate(OPTS[:n_opt]):
            if opt in keys_list[j]:
                key_a.append(a[o])
            else:
                dist_a.append(a[o])
    flip = float(np.mean(key_a)) < float(np.mean(dist_a))
    if flip:
        params = [(-a, d) for a, d in params]
        eap = -eap
        post, eap, mml = e_step(params, resp_idx, theta, wt, Z)

    n_par = N * 2 * n_opt
    bic = -2 * mml + n_par * np.log(P)
    aic = -2 * mml + 2 * n_par

    a_mat = np.stack([a for a, _ in params], axis=0)
    d_mat = np.stack([d for _, d in params], axis=0)
    return {
        "model": "MRM",
        "eap_theta": eap,
        "params_a": a_mat,
        "params_d": d_mat,
        "keys_list": list(keys_list),
        "modelfit": {
            "LogLik": mml,
            "-2LL": -2 * mml,
            "AIC": aic,
            "BIC": bic,
            "param_count": n_par,
            "n_iter": len(history),
            "history": history,
            "polarity_flip": bool(flip),
        },
        "resp_idx": resp_idx,
        "Z": Z,
        "theta_nodes": theta,
        "wt": wt,
    }


def fit_mrm_ld_twostage(
    Y: np.ndarray,
    keys_list: Sequence[str],
    mrm: Dict[str, Any],
    *,
    K_gamma: int = 11,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Approximate MRM-LD: fix MRM (a,d,θ-EAP path), estimate a*_j via 1D quad on γ.

    For each item, maximize person-sum log ∫ P(x|θ_i, γ) φ(γ)dγ with θ_i = EAP_MRM,
    W_o = +1 key / −1 distractor (Zhou & Guo Eq. 5–6). This is a **two-stage**
    approximation (not full joint MCMC), reported as sensitivity for a*.
    """
    Y = np.asarray(Y, dtype=np.int64)
    P, N, n_opt = Y.shape
    Z = mrm["Z"]
    resp_idx = mrm["resp_idx"]
    eap = np.asarray(mrm["eap_theta"], dtype=np.float64)
    a_mat = mrm["params_a"]
    d_mat = mrm["params_d"]
    g_nodes, g_wt = ghnodes_1d(K_gamma)

    OPTS = "ABCD"
    a_star = np.zeros(N)
    for j in range(N):
        a = a_mat[j]
        d = d_mat[j]
        W = np.array([1.0 if OPTS[o] in keys_list[j] else -1.0 for o in range(n_opt)])

        def nll_astar_light(x):
            ast = float(np.exp(np.clip(x[0], -5, 5)))
            slope = Z @ a
            inter = Z @ d
            ld = Z @ W
            ri = resp_idx[:, j]
            m = None
            for g, w in zip(g_nodes, g_wt):
                eta = eap[:, None] * slope[None, :] + inter[None, :] + (ast * g) * ld[None, :]
                logZ = logsumexp(eta, axis=1)
                logp = eta[np.arange(P), ri] - logZ
                term = logp + np.log(w)
                m = term if m is None else np.logaddexp(m, term)
            return float(-np.sum(m))

        opt = minimize(nll_astar_light, np.array([0.0]), method="L-BFGS-B")
        a_star[j] = float(np.exp(np.clip(opt.x[0], -5, 5)))
        if verbose:
            print(f"  item {j} a*={a_star[j]:.3f}", flush=True)

    return {
        "model": "MRM-LD_twostage",
        "a_star": a_star,
        "mean_a_star": float(np.mean(a_star)),
        "frac_a_star_gt_0.5": float(np.mean(a_star > 0.5)),
        "note": "Two-stage a* with θ fixed at MRM EAP; not joint Zhou–Guo MCMC.",
    }
