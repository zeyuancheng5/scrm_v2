from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.special import logsumexp, roots_hermitenorm

from estimators.scrm_r.fit import _fixed_gh_prior_weights
from estimators.scrm_r.quadrature import ghnodes_2d

ABSFIT_K = 31


_GRID2D_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_GRID1D_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}


def grid_2d(rho: float, K_nodes: int = ABSFIT_K) -> Tuple[Tuple[np.ndarray, np.ndarray], np.ndarray]:
    if K_nodes not in _GRID2D_CACHE:
        (th0, th1), base_w = ghnodes_2d(cov=0.0, K=int(K_nodes))
        _GRID2D_CACHE[K_nodes] = (th0, th1, base_w)
    th0, th1, base_w = _GRID2D_CACHE[K_nodes]
    w = _fixed_gh_prior_weights(base_w, th0, th1, float(rho))
    return (th0, th1), w


def grid_1d(K_nodes: int = ABSFIT_K) -> Tuple[np.ndarray, np.ndarray]:
    if K_nodes not in _GRID1D_CACHE:
        th, w = roots_hermitenorm(int(K_nodes))
        w = np.ascontiguousarray(w / np.sqrt(2.0 * np.pi), dtype=np.float64)
        th = np.ascontiguousarray(th, dtype=np.float64)
        _GRID1D_CACHE[K_nodes] = (th, w)
    return _GRID1D_CACHE[K_nodes]


def probs_from_full_beta(specs, betas, th0: np.ndarray, th1: np.ndarray) -> List[np.ndarray]:
    out = []
    for sp, beta in zip(specs, betas):
        b = sp.build_design(th0, th1)
        eta = b.offset + b.X @ np.asarray(beta, dtype=np.float64)
        eta = np.clip(eta, -75.0, 75.0)
        eta = eta - eta.max(axis=1, keepdims=True)
        pr = np.exp(eta)
        pr /= pr.sum(axis=1, keepdims=True)
        out.append(pr)
    return out


def probs_from_nrm2d(specs, betas, th0: np.ndarray, th1: np.ndarray) -> List[np.ndarray]:
    out = []
    for sp, beta in zip(specs, betas):
        u = np.asarray(beta, dtype=np.float64)
        S = sp.S
        b, a1, a2 = u[:S], u[S:2 * S], u[2 * S:3 * S]
        eta = b[None, :] + th0[:, None] * a1[None, :] + th1[:, None] * a2[None, :]
        eta = np.clip(eta, -75.0, 75.0)
        eta = eta - eta.max(axis=1, keepdims=True)
        pr = np.exp(eta)
        pr /= pr.sum(axis=1, keepdims=True)
        out.append(pr)
    return out


def probs_from_nrm1d(specs, betas, th1d: np.ndarray) -> List[np.ndarray]:
    out = []
    for sp, beta in zip(specs, betas):
        u = np.asarray(beta, dtype=np.float64)
        S = sp.S
        b, a1 = u[:S], u[S:2 * S]
        eta = b[None, :] + th1d[:, None] * a1[None, :]
        eta = np.clip(eta, -75.0, 75.0)
        eta = eta - eta.max(axis=1, keepdims=True)
        pr = np.exp(eta)
        pr /= pr.sum(axis=1, keepdims=True)
        out.append(pr)
    return out


def neg2ll_recheck(resp: np.ndarray, probs_list: Sequence[np.ndarray], w: np.ndarray) -> float:
    onehot = np.column_stack([np.eye(pr.shape[1])[y] for pr,y in zip(probs_list,resp.T)])
    logprob = np.log(np.maximum(np.column_stack(probs_list),1e-300))
    prior = np.log(np.maximum(w,1e-300))
    return -2.0*sum(float(logsumexp(onehot[j:j+32]@logprob.T+prior,axis=1).sum()) for j in range(0,len(resp),32))


def _safe_corrcoef(mat_a: np.ndarray, mat_b: np.ndarray) -> np.ndarray:
    """Pairwise Pearson correlations between columns of mat_a (P, N) and mat_b (P, N)."""
    P = mat_a.shape[0]
    a = mat_a - mat_a.mean(axis=0, keepdims=True)
    b = mat_b - mat_b.mean(axis=0, keepdims=True)
    sa = np.sqrt(np.sum(a * a, axis=0))
    sb = np.sqrt(np.sum(b * b, axis=0))
    cov = (a.T @ b)
    denom = np.outer(sa, sb)
    out = np.zeros_like(cov)
    mask = denom > 1e-12
    out[mask] = cov[mask] / denom[mask]
    return out


def compute_absfit(
    resp: np.ndarray,
    probs_list: Sequence[np.ndarray],
    w: np.ndarray,
    state_design: Sequence[Sequence[Tuple[int, int]]],
    *,
    return_worst: bool = False,
):
    P, N = resp.shape
    s_lists = [np.array([st[0] for st in states], dtype=np.float64) for states in state_design]
    r_lists = [np.array([2 * st[1] - st[0] for st in states], dtype=np.float64) for states in state_design]

    z_all, err_all, worst = [], [], []
    for i in range(N):
        S = probs_list[i].shape[1]
        cnt = np.bincount(resp[:, i], minlength=S).astype(np.float64)
        p_obs = cnt / P
        pi_hat = w @ probs_list[i]
        se = np.sqrt(np.maximum(pi_hat * (1.0 - pi_hat) / P, 1e-12))
        z = (p_obs - pi_hat) / se
        z_all.append(z)
        err_all.append(np.abs(p_obs - pi_hat))
        if return_worst:
            k = int(np.argmax(np.abs(z)))
            worst.append({
                "item": f"I{i + 1}",
                "category": k,
                "obs": round(float(p_obs[k]), 5),
                "model": round(float(pi_hat[k]), 5),
                "z": round(float(z[k]), 3),
            })
    z_flat = np.concatenate(z_all)
    err_flat = np.concatenate(err_all)

    S_obs = np.column_stack([s_lists[i][resp[:, i]] for i in range(N)])
    R_obs = np.column_stack([r_lists[i][resp[:, i]] for i in range(N)])

    Es_q = np.column_stack([probs_list[i] @ s_lists[i] for i in range(N)])
    Er_q = np.column_stack([probs_list[i] @ r_lists[i] for i in range(N)])

    mu_s = w @ Es_q
    mu_r = w @ Er_q
    var_s = np.array([float(w @ (probs_list[i] @ (s_lists[i] ** 2))) - mu_s[i] ** 2 for i in range(N)])
    var_r = np.array([float(w @ (probs_list[i] @ (r_lists[i] ** 2))) - mu_r[i] ** 2 for i in range(N)])

    # Model-implied correlation matrices
    Es_c = Es_q - mu_s[None, :]
    Er_c = Er_q - mu_r[None, :]
    cov_ss = (Es_c * w[:, None]).T @ Es_c
    cov_rr = (Er_c * w[:, None]).T @ Er_c
    cov_sr = (Es_c * w[:, None]).T @ Er_c

    sd_s = np.sqrt(np.maximum(var_s, 0.0))
    sd_r = np.sqrt(np.maximum(var_r, 0.0))

    denom_ss = np.outer(sd_s, sd_s)
    denom_rr = np.outer(sd_r, sd_r)
    denom_sr = np.outer(sd_s, sd_r)

    mod_ss = np.where(denom_ss > 1e-12, cov_ss / np.maximum(denom_ss, 1e-12), 0.0)
    mod_rr = np.where(denom_rr > 1e-12, cov_rr / np.maximum(denom_rr, 1e-12), 0.0)
    mod_sr = np.where(denom_sr > 1e-12, cov_sr / np.maximum(denom_sr, 1e-12), 0.0)

    obs_ss = _safe_corrcoef(S_obs, S_obs)
    obs_rr = _safe_corrcoef(R_obs, R_obs)
    obs_sr = _safe_corrcoef(S_obs, R_obs)

    iu, ju = np.triu_indices(N, k=1)
    off = ~np.eye(N, dtype=bool)

    res_ss = (obs_ss - mod_ss)[iu, ju]
    res_rr = (obs_rr - mod_rr)[iu, ju]
    res_sr = (obs_sr - mod_sr)[off]
    allres = np.concatenate([res_ss, res_rr, res_sr])

    metrics = {
        "n_cats": int(z_flat.size),
        "cat_mae_x1e3": float(err_flat.mean()) * 1000.0,
        "cat_max_abs_z": float(np.abs(z_flat).max()),
        "cat_pct_z_gt2": float((np.abs(z_flat) > 2.0).mean()) * 100.0,
        "cat_pct_z_gt3": float((np.abs(z_flat) > 3.0).mean()) * 100.0,
        "SRMSR_ss": float(np.sqrt(np.mean(res_ss ** 2))),
        "SRMSR_rr": float(np.sqrt(np.mean(res_rr ** 2))),
        "SRMSR_sr": float(np.sqrt(np.mean(res_sr ** 2))),
        "SRMSR_joint": float(np.sqrt(np.mean(allres ** 2))),
        "max_res_ss": float(np.abs(res_ss).max()),
        "max_res_rr": float(np.abs(res_rr).max()),
        "max_res_sr": float(np.abs(res_sr).max()),
        "neg2LL_recheck": neg2ll_recheck(resp, probs_list, w),
    }
    if return_worst:
        worst = sorted(worst, key=lambda d: -abs(d["z"]))[:5]
        return metrics, worst
    return metrics


def evaluate_model_absfit(
    model: str,
    specs,
    params: Sequence[np.ndarray],
    rho: float,
    resp: np.ndarray,
    state_design: Sequence[Sequence[Tuple[int, int]]],
    *,
    K_nodes: int = ABSFIT_K,
    return_worst: bool = False,
):
    if model == "1D-NRM":
        th1d, w = grid_1d(K_nodes=K_nodes)
        probs_list = probs_from_nrm1d(specs, params, th1d)
    elif model == "2D-NRM(unr)":
        (th0, th1), w = grid_2d(0.0, K_nodes=K_nodes)
        probs_list = probs_from_nrm2d(specs, params, th0, th1)
    else:
        (th0, th1), w = grid_2d(float(rho), K_nodes=K_nodes)
        probs_list = probs_from_full_beta(specs, params, th0, th1)
    return compute_absfit(resp, probs_list, w, state_design, return_worst=return_worst)
