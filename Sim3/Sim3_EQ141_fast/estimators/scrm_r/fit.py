"""
Fast SCRM-r MML-EM: cached linear designs + coarse-to-fine GH.

Still standard MML-EM (free-parameter L-BFGS M-step); speed from
(1) fixed GH nodes and cached item designs within each stage,
(2) Numba logits in E-step,
(3) coarse K → fine K warm-start (same identifying constraints).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from estimators.scrm_r.accelerate import (
    normalize_accel_mode,
    ramsay_step,
)
from estimators.scrm_r.lik_fast import warmup as warmup_numba
from estimators.scrm_r.models import make_scrm_r_specs
from estimators.scrm_r.mstep import mstep_one
from estimators.scrm_r.quadrature import ghnodes_2d
from estimators.scrm_r.spec import DesignBundle, ItemModelSpec

try:
    from numba import njit

    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _HAS_NUMBA = False


if _HAS_NUMBA:

    @njit(cache=True, fastmath=True)
    def _softmax_logp_obs(X, offset, beta, response):
        """
        X:(K,S,R) offset:(K,S) beta:(R,) response:(P,)
        Returns log p_k(u_j) as (K,P).
        """
        K, S, R = X.shape
        P = response.shape[0]
        out = np.empty((K, P), dtype=np.float64)
        for k in range(K):
            vmax = -1e300
            eta = np.empty(S, dtype=np.float64)
            for s in range(S):
                acc = offset[k, s]
                for r in range(R):
                    acc += X[k, s, r] * beta[r]
                if acc > 75.0:
                    acc = 75.0
                elif acc < -75.0:
                    acc = -75.0
                eta[s] = acc
                if acc > vmax:
                    vmax = acc
            denom = 0.0
            for s in range(S):
                eta[s] = np.exp(eta[s] - vmax)
                denom += eta[s]
            if denom < 1e-300:
                denom = 1e-300
            lden = np.log(denom)
            for j in range(P):
                u = response[j]
                eu = eta[u]
                if eu < 1e-300:
                    eu = 1e-300
                out[k, j] = np.log(eu) - lden
        return out

else:  # pragma: no cover
    _softmax_logp_obs = None


def _param_change(old: Sequence[np.ndarray], new: Sequence[np.ndarray]) -> float:
    return float(max(np.max(np.abs(a - b)) for a, b in zip(old, new)))


def _person_mean_s_r(
    response_index: np.ndarray, state_design: Sequence[Sequence[Tuple[int, int]]]
) -> Tuple[np.ndarray, np.ndarray]:
    P, N = response_index.shape
    sbar = np.zeros(P, dtype=np.float64)
    rbar = np.zeros(P, dtype=np.float64)
    for i in range(N):
        states = state_design[i]
        for j in range(P):
            s, h = states[int(response_index[j, i])]
            sbar[j] += s
            rbar[j] += 2 * h - s
    sbar /= N
    rbar /= N
    return sbar, rbar


def _flip_loadings(beta: np.ndarray, spec: ItemModelSpec, flip_gamma: bool, flip_theta: bool) -> np.ndarray:
    """Flip a / ρ gaps so η is unchanged after EAP polarity flip."""
    out = np.asarray(beta, dtype=np.float64).copy()
    if flip_gamma and hasattr(spec, "a_slice"):
        out[spec.a_slice] *= -1.0
    if flip_theta and hasattr(spec, "rho_slice"):
        out[spec.rho_slice] *= -1.0
    return out


def _eap_from_w(
    w: np.ndarray, th0: np.ndarray, th1: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    theta_s = np.sum(w * th0[:, None], axis=0)
    theta_h = np.sum(w * th1[:, None], axis=0)
    return theta_s, theta_h


def _build_cached_bundles(
    specs: Sequence[ItemModelSpec],
    th0: np.ndarray,
    th1: np.ndarray,
) -> List[DesignBundle]:
    return [sp.build_design(th0, th1) for sp in specs]


def _logp_from_eta(eta: np.ndarray, response: np.ndarray) -> np.ndarray:
    """eta:(K,S) response:(P,) → log p_k(u_j) as (K,P)."""
    eta = np.clip(eta, -75.0, 75.0)
    eta = eta - eta.max(axis=1, keepdims=True)
    exp_eta = np.exp(eta)
    p = exp_eta / np.maximum(exp_eta.sum(axis=1, keepdims=True), 1e-300)
    return np.log(np.maximum(p[:, response], 1e-300))


def e_step_cached(
    specs: Sequence[ItemModelSpec],
    params: Sequence[np.ndarray],
    response_index: np.ndarray,
    bundles: Sequence[DesignBundle],
    weight: np.ndarray,
    th0: Optional[np.ndarray] = None,
    th1: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """E-step with prebuilt X; Numba logits when available."""
    N = len(specs)
    P = response_index.shape[0]
    K = bundles[0].X.shape[0]
    itemsum = np.zeros((K, P), dtype=np.float64)
    for i in range(N):
        sp = specs[i]
        beta = np.asarray(params[i], dtype=np.float64)
        resp = np.ascontiguousarray(response_index[:, i], dtype=np.int64)
        if getattr(sp, "design_depends_on_beta", False) and hasattr(sp, "eta_and_jac"):
            if th0 is None or th1 is None:
                raise ValueError("nonlinear E-step requires th0/th1")
            eta, _ = sp.eta_and_jac(th0, th1, beta)
            itemsum += _logp_from_eta(eta, resp)
            continue
        X = np.ascontiguousarray(bundles[i].X, dtype=np.float64)
        off = np.ascontiguousarray(bundles[i].offset, dtype=np.float64)
        if _HAS_NUMBA:
            itemsum += _softmax_logp_obs(X, off, beta, resp)
        else:
            eta = off + X @ beta
            itemsum += _logp_from_eta(eta, resp)
    itemsum += np.log(np.maximum(weight, 1e-300))[:, None]
    lse = logsumexp(itemsum, axis=0)
    w = np.exp(itemsum - lse)
    return w, float(np.sum(lse))


def _mstep_cached(
    specs: Sequence[ItemModelSpec],
    params: Sequence[np.ndarray],
    bundles: Sequence[DesignBundle],
    w: np.ndarray,
    response_index: np.ndarray,
    maxiter: int,
    th0: Optional[np.ndarray] = None,
    th1: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    out = []
    for i, sp in enumerate(specs):
        out.append(
            mstep_one(
                sp,
                params[i],
                bundles[i],
                w,
                response_index[:, i],
                maxiter=maxiter,
                th0=th0,
                th1=th1,
            )
        )
    return out


def _update_cov_from_posterior(
    w: np.ndarray, th0: np.ndarray, th1: np.ndarray, P: int
) -> float:
    """M-step for Corr(γ,θ) with both latent variances fixed to one."""
    w_sum = w.sum(axis=1)
    second_sum = float(np.dot(w_sum, th0 * th0 + th1 * th1))
    cross_sum = float(np.dot(w_sum, th0 * th1))

    def neg_expected_log_density(rho: float) -> float:
        one_minus_rho2 = max(1.0 - rho * rho, 1e-12)
        q = -0.5 * P * np.log(one_minus_rho2)
        q -= 0.5 * (second_sum - 2.0 * rho * cross_sum) / one_minus_rho2
        return float(-q)

    opt = minimize_scalar(
        neg_expected_log_density,
        bounds=(-0.99, 0.99),
        method="bounded",
        options={"xatol": 1e-10, "maxiter": 100},
    )
    if not opt.success or not np.isfinite(opt.x):
        raise RuntimeError("rho M-step failed")
    return float(np.clip(opt.x, -0.99, 0.99))


def _fixed_gh_prior_weights(
    base_weight: np.ndarray,
    th0: np.ndarray,
    th1: np.ndarray,
    cov: float,
) -> np.ndarray:
    """Reweight a fixed independent-normal GH grid for Corr(γ,θ)=cov."""
    rho = float(np.clip(cov, -0.99, 0.99))
    one_minus_rho2 = max(1.0 - rho * rho, 1e-12)
    independent_quad = th0 * th0 + th1 * th1
    correlated_quad = (independent_quad - 2.0 * rho * th0 * th1) / one_minus_rho2
    log_ratio = -0.5 * np.log(one_minus_rho2)
    log_ratio -= 0.5 * (correlated_quad - independent_quad)
    log_weight = np.log(np.maximum(base_weight, 1e-300)) + log_ratio
    log_weight -= logsumexp(log_weight)
    return np.exp(log_weight)


def _em_loop_cached(
    specs: List[ItemModelSpec],
    params: List[np.ndarray],
    response_index: np.ndarray,
    K: int,
    *,
    max_iter: int,
    protect_iter: int,
    tol_nll: float,
    tol_change: float,
    mstep_maxiter: int,
    verbose: bool,
    accelerate: str = "none",
    accel_min_iter: int = 15,
    cov: float = 0.0,
    est_cov: bool = False,
    stable_iter: int = 1,
    require_both_criteria: bool = False,
    stable_min_hits: int = 1,
    parameter_change_only: bool = False,
    one_dim: bool = False,
) -> Tuple[List[np.ndarray], float, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    MML-EM with optional Corr(γ,θ) update.

    Quadrature nodes and item designs remain fixed throughout a stage. When
    ``est_cov=True``, the current covariance reweights the fixed grid before
    each E-step and is updated in the M-step from the posterior node masses.
    """
    accel_mode = normalize_accel_mode(accelerate)
    cov = float(np.clip(cov, -0.99, 0.99))
    if one_dim:
        from scipy.special import roots_hermitenorm

        th0_1d, bw_1d = roots_hermitenorm(K)
        th0 = np.ascontiguousarray(th0_1d, dtype=np.float64)
        th1 = np.zeros_like(th0)
        base_weight = np.ascontiguousarray(bw_1d / np.sqrt(2.0 * np.pi), dtype=np.float64)
        weight = base_weight.copy()
        est_cov = False
        cov = 0.0
    else:
        (th0, th1), base_weight = ghnodes_2d(cov=0.0, K=K)
        weight = _fixed_gh_prior_weights(base_weight, th0, th1, cov)
    bundles = _build_cached_bundles(specs, th0, th1)
    if _HAS_NUMBA:
        warmup_numba(bundles[0].X.shape)
    P_obs = int(response_index.shape[0])

    def _set_cov(rho: float) -> None:
        nonlocal weight, cov
        cov = float(np.clip(rho, -0.99, 0.99))
        weight = _fixed_gh_prior_weights(base_weight, th0, th1, cov)

    def _eval_ll(p: Sequence[np.ndarray]) -> float:
        _, ll = e_step_cached(
            specs, p, response_index, bundles, weight, th0=th0, th1=th1
        )
        return float(ll)

    LL_list: List[float] = []
    change_list: List[float] = []
    cov_list: List[float] = []
    item_change_list: List[float] = []
    rho_change_list: List[float] = []
    itertime = 0
    w = np.zeros((0, P_obs))
    mml_LL = -1e300
    stop_reason = "max_iter"
    last_nll_rate = float("nan")
    last_param_change = float("nan")
    accel_count = 0
    param_hist: List[List[np.ndarray]] = []
    num_dip_streak = 0
    stable_streak = 0
    stable_n = max(1, int(stable_iter))
    both_ok_history: List[int] = []
    min_hits = max(1, int(stable_min_hits))
    stable_params: List[np.ndarray] | None = None
    stable_cov = float(cov)
    stable_nll_rate = float("nan")
    stable_param_change = float("nan")

    def _window_accepts(hit: bool) -> bool:
        both_ok_history.append(int(hit))
        if len(both_ok_history) > stable_n:
            both_ok_history.pop(0)
        return len(both_ok_history) >= stable_n and sum(both_ok_history) >= min_hits

    def _restore_stable_snapshot() -> None:
        nonlocal params, cov, last_nll_rate, last_param_change
        if stable_params is None:
            return
        params = _copy_params_list(stable_params)
        last_nll_rate = float(stable_nll_rate)
        last_param_change = float(stable_param_change)
        if est_cov and abs(cov - stable_cov) > 1e-15:
            _set_cov(stable_cov)

    while itertime < max_iter:
        params_old = [p.copy() for p in params]
        cov_old = float(cov)
        w, mml_LL = e_step_cached(
            specs, params, response_index, bundles, weight, th0=th0, th1=th1
        )
        LL_list.append(mml_LL)

        if est_cov:
            _set_cov(_update_cov_from_posterior(w, th0, th1, P_obs))
            cov_list.append(float(cov))

        nll_old = LL_list[-2] if len(LL_list) > 1 else -1e50
        nll_rate = (nll_old - mml_LL) / nll_old if nll_old != 0 else 0.0
        last_nll_rate = float(nll_rate)
        if verbose:
            print(
                f"[SCRM-r] K={K} iter={itertime:3d} LL={mml_LL:.4f} "
                f"nll_rate={nll_rate:.3e} cov={cov:.3f}"
            )

        params = _mstep_cached(
            specs,
            params,
            bundles,
            w,
            response_index,
            maxiter=mstep_maxiter,
            th0=th0,
            th1=th1,
        )
        item_change = _param_change(params_old, params)
        rho_change = abs(float(cov) - float(cov_old)) if est_cov else 0.0
        change = max(float(item_change), float(rho_change))
        change_list.append(change)
        item_change_list.append(float(item_change))
        rho_change_list.append(float(rho_change))
        last_param_change = float(change)
        if verbose:
            print(f"[SCRM-r] K={K} iter={itertime:3d} max|dparam|={change:.3e}")

        if accel_mode != "none" and itertime >= accel_min_iter:
            w_m, ll_m = e_step_cached(
                specs, params, response_index, bundles, weight, th0=th0, th1=th1
            )
            applied = False
            if accel_mode == "ramsay" and param_hist:
                params_a, ll_a, ok = ramsay_step(
                    param_hist[-1], params, ll_m, _eval_ll, specs
                )
                if ok and ll_a > ll_m + 1e-6:
                    params = params_a
                    w, mml_LL = e_step_cached(
                        specs, params, response_index, bundles, weight, th0=th0, th1=th1
                    )
                    LL_list[-1] = mml_LL
                    applied = True
            if applied:
                accel_count += 1
                if verbose:
                    print(f"[SCRM-r] K={K} iter={itertime:3d} accel={accel_mode} LL={mml_LL:.4f}")

        param_hist.append(_copy_params_list(params))
        if len(param_hist) > 3:
            param_hist.pop(0)

        if itertime >= protect_iter:
            param_ok = np.isfinite(change) and change < tol_change
            if parameter_change_only:
                if param_ok:
                    stop_reason = "param_stable"
                    itertime += 1
                    if verbose:
                        print(
                            f"[SCRM-r] K={K} EM finished by current-iteration "
                            f"parameter criterion after {itertime} iterations"
                        )
                    break
                itertime += 1
                continue
            if nll_rate < 0:
                params = params_old
                mml_LL = nll_old
                LL_list[-1] = mml_LL
                if est_cov and abs(cov - cov_old) > 1e-15:
                    _set_cov(cov_old)
                # Tiny quadrature-level dips are numerical: roll back and
                # continue rather than aborting the EM path.
                dip_tol = max(float(tol_nll) * 100.0, 1e-5)
                if abs(float(nll_rate)) <= dip_tol:
                    num_dip_streak += 1
                    if (require_both_criteria or parameter_change_only) and stable_n > 1 and _window_accepts(False):
                        _restore_stable_snapshot()
                        stop_reason = "param_stable" if parameter_change_only else "stable"
                        break
                    if verbose:
                        print(
                            f"[SCRM-r] K={K} iter={itertime} numerical LL dip "
                            f"(nll_rate={nll_rate:.3e}); rolled back, continuing"
                        )
                    if num_dip_streak >= 5:
                        if parameter_change_only or stable_n > 1:
                            # Parameter-only protocol: likelihood dips never count
                            # as convergence; keep rolling back until parameters
                            # satisfy the threshold or max_iter is reached.
                            num_dip_streak = 0
                            itertime += 1
                            continue
                        stop_reason = "nll"
                        if verbose:
                            print(
                                f"[SCRM-r] K={K} EM finished after repeated numerical "
                                f"LL dips at iter {itertime}"
                            )
                        break
                    itertime += 1
                    continue
                num_dip_streak = 0
                stop_reason = "ll_revert"
                if verbose:
                    print(f"[SCRM-r] K={K} EM finished by LL revert at iter {itertime}")
                break
            num_dip_streak = 0
            both_ok = (
                np.isfinite(mml_LL)
                and nll_rate >= 0
                and nll_rate < tol_nll
                and change < tol_change
            )
            strict_hit = param_ok if parameter_change_only else both_ok
            if require_both_criteria or parameter_change_only:
                if stable_n > 1:
                    if strict_hit:
                        stable_params = _copy_params_list(params)
                        stable_cov = float(cov)
                        stable_nll_rate = float(nll_rate)
                        stable_param_change = float(change)
                    if _window_accepts(strict_hit):
                        _restore_stable_snapshot()
                        stop_reason = "param_stable" if parameter_change_only else "stable"
                        if verbose:
                            print(
                                f"[SCRM-r] K={K} EM finished by {stop_reason} criteria "
                                f"({min_hits}+ hits in window {stable_n}) at iter {itertime}"
                            )
                        break
                elif strict_hit:
                    stop_reason = "param_stable" if parameter_change_only else "stable"
                    if verbose:
                        print(f"[SCRM-r] K={K} EM finished by {stop_reason} criteria at iter {itertime}")
                    break
            elif stable_n > 1:
                if both_ok:
                    stable_streak += 1
                    if stable_streak >= stable_n:
                        stop_reason = "stable"
                        if verbose:
                            print(
                                f"[SCRM-r] K={K} EM finished by stable criteria "
                                f"({stable_n} consecutive) at iter {itertime}"
                            )
                        break
                else:
                    stable_streak = 0
            else:
                if change < tol_change:
                    stop_reason = "param_change"
                    if verbose:
                        print(
                            f"[SCRM-r] K={K} EM finished by param change at iter {itertime} "
                            f"(max|dparam|={change:.3e} < {tol_change:.3e})"
                        )
                    break
                if nll_rate < tol_nll:
                    stop_reason = "nll"
                    if verbose:
                        print(f"[SCRM-r] K={K} EM finished by NLL at iter {itertime}")
                    break

        itertime += 1
    else:
        stop_reason = "max_iter"
        if verbose:
            print(f"[SCRM-r] K={K} EM reached max_iter={max_iter}")

    # Final E-step evaluates the parameters retained by the last M-step.
    w, mml_LL = e_step_cached(
        specs, params, response_index, bundles, weight, th0=th0, th1=th1
    )
    if LL_list:
        LL_list[-1] = mml_LL
    else:
        LL_list.append(mml_LL)
    theta_s, theta_h = _eap_from_w(w, th0, th1)
    # max_iter is never reclassified as success; ll_revert with est_cov is unstable.
    if stop_reason == "max_iter":
        converged = False
    elif stop_reason == "ll_revert":
        converged = False
    else:
        converged = stop_reason in {"nll", "param_change", "stable", "param_stable"}
    tech = {
        "LL_list": LL_list,
        "change_list": change_list,
        "cov_list": cov_list,
        "item_change_list": item_change_list,
        "rho_change_list": rho_change_list,
        "itertime": itertime,
        "K": K,
        "stage": f"K{K}",
        "stop_reason": stop_reason,
        "converged": bool(converged),
        "last_nll_rate": last_nll_rate,
        "last_param_change": last_param_change,
        "accelerate": accel_mode,
        "accel_count": int(accel_count),
        "cov": float(cov),
        "est_cov": bool(est_cov),
        "quadrature_mode": "fixed_nodes_reweighted_prior",
        "rho_mstep": "expected_latent_logdensity",
        "parameter_change_only": bool(parameter_change_only),
        "rho_change_included": bool(est_cov),
    }
    return params, mml_LL, theta_s, theta_h, tech


def _copy_params_list(params: Sequence[np.ndarray]) -> List[np.ndarray]:
    return [np.asarray(p, dtype=np.float64).copy() for p in params]


def fit_scrm_r(
    P: int,
    N: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    response_index: np.ndarray,
    *,
    K_coarse: int = 11,
    K_fine: int = 21,
    coarse_to_fine: bool = True,
    kickoff_point: float = 0.01,
    max_iter_coarse: int = 50,
    max_iter_fine: int = 35,
    max_iter_single: int = 50,
    protect_coarse: int = 8,
    protect_fine: int = 3,
    tol_nll: float = 1e-8,
    tol_change_coarse: float = 1e-4,
    tol_change_fine: float = 1e-4,
    mstep_maxiter_coarse: int = 100,
    mstep_maxiter_fine: int = 100,
    accelerate: str = "none",
    accel_min_iter: int = 15,
    verbose: bool = False,
    params_init: Optional[Sequence[np.ndarray]] = None,
    rho_nonneg: bool = False,
    a_nonneg: bool = False,
) -> Dict[str, Any]:
    """
    SCRM-r MML-EM (Corr(γ,θ)=0).

    Parameters
    ----------
    coarse_to_fine :
        If True (default legacy), warm-start with K_coarse then refine at K_fine.
        If False, fit only at K_fine (single-stage K=21); use via ``fit_scrm_r_rho_warm``.
    accelerate :
        ``none`` (default) or ``ramsay`` — optional EM extrapolation
        after each M-step (likelihood safeguarded). Applied only from
        ``accel_min_iter`` onward (default 15).
    accel_min_iter :
        Minimum EM iteration before acceleration is attempted.
    rho_nonneg :
        If True, constrain free ρ steps ≥ 0 so R_r is nondecreasing in r.
        Post-EM θ polarity control is disabled (no EAP_θ / ρ flip); only γ
        may still be oriented to mean s. Prefer warm-start from a free fit
        with ρ projected to ≥0 when comparing nested models.
    a_nonneg :
        If True, constrain free a steps ≥ 0 so A_s is nondecreasing in s.
        Post-EM γ polarity control is disabled when combined with monotone A.

    Returns dict with params, modelfit, theta_s (γ EAP), theta_h (θ EAP), technical.
    """
    del N  # inferred from designs
    accel = normalize_accel_mode(accelerate)
    response_index = np.asarray(response_index, dtype=np.int64, order="C")
    specs = make_scrm_r_specs(
        m_design, n_design, state_design, rho_nonneg=rho_nonneg, a_nonneg=a_nonneg
    )
    if params_init is not None:
        params = [np.asarray(p, dtype=np.float64).copy() for p in params_init]
        for p, sp in zip(params, specs):
            if sp.a_nonneg:
                sl = sp.a_slice
                p[sl.start] = 0.0
                p[sl.start + 1 : sl.stop] = np.maximum(p[sl.start + 1 : sl.stop], 0.0)
            if sp.rho_nonneg:
                sl = sp.rho_slice
                p[sl.start + 1 : sl.stop] = np.maximum(p[sl.start + 1 : sl.stop], 0.0)
                p[sl.start] = 0.0
    else:
        params = [
            sp.init_param(response_index[:, i], kickoff_point) for i, sp in enumerate(specs)
        ]

    if coarse_to_fine:
        params, ll_c, _, _, tech_c = _em_loop_cached(
            specs,
            params,
            response_index,
            K_coarse,
            max_iter=max_iter_coarse,
            protect_iter=protect_coarse,
            tol_nll=tol_nll,
            tol_change=tol_change_coarse,
            mstep_maxiter=mstep_maxiter_coarse,
            verbose=verbose,
            accelerate=accel,
            accel_min_iter=accel_min_iter,
        )
        params, mml_LL, theta_s, theta_h, tech_f = _em_loop_cached(
            specs,
            params,
            response_index,
            K_fine,
            max_iter=max_iter_fine,
            protect_iter=protect_fine,
            tol_nll=tol_nll,
            tol_change=tol_change_fine,
            mstep_maxiter=mstep_maxiter_fine,
            verbose=verbose,
            accelerate=accel,
            accel_min_iter=accel_min_iter,
        )
    else:
        ll_c = float("nan")
        tech_c = {
            "LL_list": [],
            "change_list": [],
            "itertime": 0,
            "K": K_fine,
            "stage": "skipped",
            "stop_reason": "skipped",
            "converged": True,
            "last_nll_rate": float("nan"),
            "last_param_change": float("nan"),
            "accelerate": accel,
            "accel_count": 0,
        }
        params, mml_LL, theta_s, theta_h, tech_f = _em_loop_cached(
            specs,
            params,
            response_index,
            K_fine,
            max_iter=max_iter_single,
            protect_iter=protect_fine,
            tol_nll=tol_nll,
            tol_change=tol_change_fine,
            mstep_maxiter=mstep_maxiter_fine,
            verbose=verbose,
            accelerate=accel,
            accel_min_iter=accel_min_iter,
        )

    # Polarity post-processing
    # - γ: still sign-indeterminate → orient so EAP(γ) ~ mean s (flip a).
    # - θ: if rho_nonneg, R is constrained nondecreasing → θ direction is fixed
    #       by the model; skip all θ/ρ polarity logic (no EAP flip, no ρ flip).
    sbar, rbar = _person_mean_s_r(response_index, state_design)
    flip_g = False
    if not a_nonneg:
        flip_g = bool(np.corrcoef(theta_s, sbar)[0, 1] < 0)
    if flip_g:
        theta_s = -theta_s
        params = [_flip_loadings(p, sp, True, False) for p, sp in zip(params, specs)]

    flip_t = False
    if not rho_nonneg:
        flip_t = bool(np.corrcoef(theta_h, rbar)[0, 1] < 0)
        if flip_t:
            theta_h = -theta_h
            params = [_flip_loadings(p, sp, False, True) for p, sp in zip(params, specs)]
    # else: θ polarity control OFF under ρ≥0

    param_count = sum(sp.n_free() for sp in specs)
    n_iter = int(tech_c["itertime"]) + int(tech_f["itertime"])
    stop_reason = str(tech_f["stop_reason"])
    converged = bool(tech_f["converged"])
    modelfit = {
        "LogLik": mml_LL,
        "-2LL": -2 * mml_LL,
        "AIC": -2 * mml_LL + 2 * param_count,
        "BIC": -2 * mml_LL + np.log(P) * param_count,
        "CAIC": -2 * mml_LL + param_count * (np.log(P) + 1),
        "param_count": param_count,
        "converged": converged,
        "stop_reason": stop_reason,
        "n_iter": n_iter,
        "last_nll_rate": float(tech_f["last_nll_rate"]),
        "last_param_change": float(tech_f["last_param_change"]),
    }
    return {
        "params": params,
        "specs": specs,
        "model": "SCRM-r_rho_nonneg" if rho_nonneg else "SCRM-r",
        "modelfit": modelfit,
        "cov_est": 0.0,
        "raw": ([], [], theta_s, theta_h, 0.0),
        "technical": {
            "LL_list": tech_f["LL_list"],
            "change_list": tech_f["change_list"],
            "itertime": n_iter,
            "itertime_coarse": tech_c["itertime"],
            "itertime_fine": tech_f["itertime"],
            "stop_reason_coarse": tech_c["stop_reason"],
            "stop_reason_fine": tech_f["stop_reason"],
            "converged_coarse": tech_c["converged"],
            "converged_fine": tech_f["converged"],
            "K_coarse": K_coarse,
            "K_fine": K_fine,
            "use_testlet": False,
            "K": K_fine,
            "fast_path": "estimators.scrm_r.fit.fit_scrm_r",
            "ll_coarse": ll_c,
            "polarity_flip_gamma": flip_g,
            "polarity_flip_theta": flip_t,
            "polarity_theta_disabled": bool(rho_nonneg),
            "polarity_gamma_disabled": bool(a_nonneg),
            "rho_nonneg": bool(rho_nonneg),
            "a_nonneg": bool(a_nonneg),
            "stop_reason": stop_reason,
            "converged": converged,
            "coarse_to_fine": bool(coarse_to_fine),
            "accelerate": accel,
            "accel_count": int(tech_c.get("accel_count", 0)) + int(tech_f.get("accel_count", 0)),
        },
        "theta_s": theta_s,
        "theta_h": theta_h,
    }


# alias matching mml_gh naming
fit_scrm_r_fast = fit_scrm_r


def scrm_r_params_gap_init(
    specs: Sequence[ItemModelSpec],
    response_index: np.ndarray,
    *,
    kickoff_point: float = 0.01,
    a_gap: float = 0.5,
    rho_gap: float = 0.5,
    rng: np.random.Generator | None = None,
) -> List[np.ndarray]:
    """
    Frequency-based b; non-zero ladder gaps on a[1:], rho[1:].

    Mirrors ``_l2_params_init`` for SCRM-r — avoids a=ρ=0 cold basin in one start.
    """
    params: List[np.ndarray] = []
    for i, sp in enumerate(specs):
        beta = sp.init_param(response_index[:, i], kickoff_point)
        a = np.asarray(beta[sp.a_slice], dtype=np.float64).copy()
        rho = np.asarray(beta[sp.rho_slice], dtype=np.float64).copy()
        if a.size > 1:
            a[0] = 0.0
            a[1:] = (
                rng.uniform(0.3, 1.0, size=a.size - 1)
                if rng is not None
                else float(a_gap)
            )
        if rho.size > 1:
            rho[0] = 0.0
            rho[1:] = (
                rng.uniform(0.3, 1.0, size=rho.size - 1)
                if rng is not None
                else float(rho_gap)
            )
        beta[sp.a_slice] = a
        beta[sp.rho_slice] = rho
        params.append(beta)
    return params


def project_rho_nonneg(
    params: Sequence[np.ndarray], specs: Sequence[ItemModelSpec]
) -> List[np.ndarray]:
    """Clip free ρ steps to ≥0 (anchors stay 0)."""
    out: List[np.ndarray] = []
    for p, sp in zip(params, specs):
        q = np.asarray(p, dtype=np.float64).copy()
        sl = sp.rho_slice
        q[sl.start] = 0.0
        q[sl.start + 1 : sl.stop] = np.maximum(q[sl.start + 1 : sl.stop], 0.0)
        out.append(q)
    return out


def project_a_nonneg(
    params: Sequence[np.ndarray], specs: Sequence[ItemModelSpec]
) -> List[np.ndarray]:
    """Clip free a steps to ≥0 (anchor a0 stays 0)."""
    out: List[np.ndarray] = []
    for p, sp in zip(params, specs):
        q = np.asarray(p, dtype=np.float64).copy()
        sl = sp.a_slice
        q[sl.start] = 0.0
        q[sl.start + 1 : sl.stop] = np.maximum(q[sl.start + 1 : sl.stop], 0.0)
        out.append(q)
    return out


def project_gaps_nonneg(
    params: Sequence[np.ndarray],
    specs: Sequence[ItemModelSpec],
    *,
    a_nonneg: bool = True,
    rho_nonneg: bool = True,
) -> List[np.ndarray]:
    """Project free a and/or ρ gaps to ≥0."""
    out = [np.asarray(p, dtype=np.float64).copy() for p in params]
    if a_nonneg:
        out = project_a_nonneg(out, specs)
    if rho_nonneg:
        out = project_rho_nonneg(out, specs)
    return out


def fit_scrm_r_multistart(
    P: int,
    N: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    response_index: np.ndarray,
    *,
    rho_nonneg: bool = False,
    n_random: int = 8,
    include_cold: bool = True,
    include_warm_free: bool = True,
    seed: int = 0,
    verbose: bool = False,
    **fit_kwargs,
) -> Dict[str, Any]:
    """
    Multi-start SCRM-r EM: run several inits, keep the highest LogLik.

    Starts (as applicable)
    ----------------------
    cold : frequency-based b, a=ρ=0 (default ``init_param``)
    warm_free : fit unconstrained SCRM-r, project ρ≥0, re-fit (only if ``rho_nonneg``)
    random×n_random : ``SCRM-rSpec.init_param_random`` (respects ρ≥0 bounds)

    Extra keyword args are forwarded to each ``fit_scrm_r`` call (except
    ``params_init`` / ``rho_nonneg`` / ``verbose`` which are controlled here).

    Returns the winning ``fit_scrm_r`` dict, with ``technical['multistart']`` summary.
    """
    fit_kwargs = dict(fit_kwargs)
    fit_kwargs.pop("params_init", None)
    fit_kwargs.pop("rho_nonneg", None)

    starts: List[Tuple[str, Optional[Sequence[np.ndarray]]]] = []
    if include_cold:
        starts.append(("cold", None))

    if include_warm_free and rho_nonneg:
        if verbose:
            print("[multistart] fitting free SCRM-r for warm init...", flush=True)
        free = fit_scrm_r(
            P,
            N,
            m_design,
            n_design,
            state_design,
            response_index,
            rho_nonneg=False,
            verbose=False,
            **fit_kwargs,
        )
        warm_init = project_rho_nonneg(free["params"], free["specs"])
        starts.append(("warm_free", warm_init))

    rng = np.random.default_rng(seed)
    specs_probe = make_scrm_r_specs(
        m_design, n_design, state_design, rho_nonneg=rho_nonneg
    )
    response_index = np.asarray(response_index, dtype=np.int64, order="C")
    for s in range(int(n_random)):
        init = [
            sp.init_param_random(response_index[:, i], rng)
            for i, sp in enumerate(specs_probe)
        ]
        starts.append((f"random_{s}", init))

    records = []
    best: Optional[Dict[str, Any]] = None
    best_ll = -np.inf
    best_name = ""

    for name, init in starts:
        if verbose:
            print(f"[multistart] start={name}", flush=True)
        out = fit_scrm_r(
            P,
            N,
            m_design,
            n_design,
            state_design,
            response_index,
            params_init=init,
            rho_nonneg=rho_nonneg,
            verbose=False,
            **fit_kwargs,
        )
        ll = float(out["modelfit"]["LogLik"])
        records.append(
            {
                "start": name,
                "LogLik": ll,
                "neg2LL": float(out["modelfit"]["-2LL"]),
                "BIC": float(out["modelfit"]["BIC"]),
                "flip_gamma": bool(out["technical"]["polarity_flip_gamma"]),
            }
        )
        if ll > best_ll + 1e-8:
            best_ll = ll
            best = out
            best_name = name

    assert best is not None
    best["technical"] = dict(best["technical"])
    best["technical"]["multistart"] = {
        "winner": best_name,
        "n_starts": len(starts),
        "records": records,
        "seed": int(seed),
        "n_random": int(n_random),
        "include_cold": bool(include_cold),
        "include_warm_free": bool(include_warm_free and rho_nonneg),
    }
    best["technical"]["fast_path"] = "SCRM_SCRM-r.fit_scrm_r_multistart"
    if verbose:
        print(f"[multistart] winner={best_name} LogLik={best_ll:.4f}", flush=True)
    return best
