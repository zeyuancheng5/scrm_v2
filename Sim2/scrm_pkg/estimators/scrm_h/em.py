"""Generic MML-EM-GH driver for design-matrix (s,h) models."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from estimators.scrm_h.estep import (
    build_cached_bundles,
    can_use_cached_estep,
    e_step,
    e_step_cached,
)
from estimators.scrm_h.lik_fast import _HAS_NUMBA, warmup as warmup_numba
from estimators.scrm_h.models import make_item_specs
from estimators.scrm_h.mstep import m_step_items
from estimators.scrm_h.quadrature import ghnodes_2d, ghnodes_3d
from estimators.scrm_h.spec import ItemModelSpec
from estimators.scrm_r.accelerate import (
    normalize_accel_mode,
    ramsay_step,
)
from estimators.scrm_r.fit import (
    _fixed_gh_prior_weights,
    _update_cov_from_posterior,
)


def _param_change(old: Sequence[np.ndarray], new: Sequence[np.ndarray]) -> float:
    return float(max(np.max(np.abs(a - b)) for a, b in zip(old, new)))


def _is_testlet_model(specs: Sequence[ItemModelSpec], model: str) -> bool:
    if specs and any(getattr(sp, "uses_testlet", False) for sp in specs):
        return True
    key = model.strip().upper().replace("-", "_")
    return key in {"SCRM-hR_TESTLET", "SCRM-hRTESTLET", "ADDR_TESTLET", "SCRM-hR_TL", "SCRM-hR_TESTLET"}


def _quadrature(cov: float, K: int, use_testlet: bool):
    if use_testlet:
        (th0, th1, th2), weight = ghnodes_3d(cov=cov, K=K)
    else:
        (th0, th1), weight = ghnodes_2d(cov=cov, K=K)
        th2 = None
    return th0, th1, th2, weight


def _eap_from_w(
    w: np.ndarray, th0: np.ndarray, th1: np.ndarray, th2: Optional[np.ndarray]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standard GH-EAP: E[θ|X] = Σ_k θ_k w_k with w ∝ L(X|θ_k) φ_GH(θ_k)."""
    theta_s = np.sum(w * th0[:, None], axis=0)
    theta_h = np.sum(w * th1[:, None], axis=0)
    if th2 is None:
        return theta_s, theta_h, np.zeros(w.shape[1], dtype=np.float64)
    theta_xi = np.sum(w * th2[:, None], axis=0)
    return theta_s, theta_h, theta_xi


def _copy_params_list(params: Sequence[np.ndarray]) -> List[np.ndarray]:
    return [np.asarray(p, dtype=np.float64).copy() for p in params]


def fit_mml_em(
    P: int,
    N: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence[Sequence[Tuple[int, int]]],
    response_index: np.ndarray,
    model: str = "L1",
    *,
    K: int = 21,
    cov_init: float = 0.0,
    est_cov: bool = False,
    max_iter: int = 200,
    protect_iter: int = 10,
    tol_nll: float = 1e-10,
    tol_change: float = 1e-4,
    kickoff_point: float = 0.01,
    num_threads: int = 1,
    mstep_maxiter: int = 100,
    verbose: bool = True,
    specs: Optional[List[ItemModelSpec]] = None,
    params_init: Optional[Sequence[np.ndarray]] = None,
    mstep_backend: str = "serial",
    omega_ecm: bool = True,
    mstep_method: str = "lbfgs_free",
    accelerate: str = "none",
    accel_min_iter: int = 15,
    stable_iter: int = 1,
    require_both_criteria: bool = False,
    stable_min_hits: int = 1,
    parameter_change_only: bool = False,
    **model_kwargs,
) -> Dict[str, Any]:
    """
    Fit a layered (s,h) multinomial model by MML-EM with 2D/3D GH quadrature.

    Parameters
    ----------
    model : str
        'L0', 'L1'/'SCRM', 'SCRM-h'/'Add', 'L3'/'AddInteract', 'SCRM-r_testlet', ...
    K : int
        1D GH size per dimension. 2D models use K^2 nodes; testlet uses K^3.
        Prefer K≈11–15 for SCRM-r_testlet.
    est_cov : bool
        If True, update Corr(γ,θ) each E-step (scrm est_cov); default False
        keeps prior corr = cov_init (usually 0), matching historical scrm default.
    tol_change : float
        Stop when max absolute parameter change across items falls below
        this value (default ``1e-4`` = 0.0001) after an M-step.
    params_init : optional
        Warm-start item parameters (length N).
    mstep_backend : {'serial'}
        Item M-steps run sequentially (SCRM-r-style); thread pool removed.
    mstep_method : {'lbfgs_free','fisher_one','nr_free','slsqp'}
        Free-parameter L-BFGS-B (default); one-step Fisher scoring (fisher_one);
        damped Newton (nr_free); or constrained SLSQP.
    omega_ecm : bool
        For SCRM-r-int, freeze A_s,R_r within each M-step (fast ECM).
    testlet_f : {'s','r','a','sh'}
        State contrast for testlet loading (default 's').
    accelerate :
        ``none`` (default) or ``ramsay`` — EM extrapolation (LL safeguarded).
    accel_min_iter :
        Minimum EM iteration before acceleration is attempted.
    """
    accel = normalize_accel_mode(accelerate)
    response_index = np.asarray(response_index, dtype=np.int64, order="C")
    if response_index.shape != (P, N):
        raise ValueError(f"response_index shape {response_index.shape} != ({P}, {N})")

    if specs is None:
        specs = make_item_specs(model, m_design, n_design, state_design, **model_kwargs)
    else:
        if len(specs) != N:
            raise ValueError("len(specs) must equal N")

    use_testlet = _is_testlet_model(specs, model)

    if params_init is not None:
        if len(params_init) != N:
            raise ValueError("params_init length must equal N")
        params = [np.asarray(p, dtype=np.float64).copy() for p in params_init]
        for i, sp in enumerate(specs):
            if params[i].shape[0] != sp.n_params:
                raise ValueError(
                    f"params_init[{i}] length {params[i].shape[0]} != n_params {sp.n_params}"
                )
    else:
        params = [sp.init_param(response_index[:, i], kickoff_point) for i, sp in enumerate(specs)]
    cov = float(cov_init)
    LL_list: List[float] = []
    change_list: List[float] = []
    cov_list: List[float] = []
    item_change_list: List[float] = []
    rho_change_list: List[float] = []
    itertime = 0
    stop_reason = "max_iter"
    last_nll_rate = float("nan")
    theta_s_est = np.zeros(P)
    theta_h_est = np.zeros(P)
    theta_xi_est = np.zeros(P)
    w = np.zeros((0, P))
    th0 = th1 = weight = np.zeros(0)
    th2: Optional[np.ndarray] = None
    bundles: List = []
    accel_count = 0
    param_hist: List[List[np.ndarray]] = []
    stable_n = max(1, int(stable_iter))
    min_hits = max(1, int(stable_min_hits))
    both_ok_history: List[int] = []
    stable_params: List[np.ndarray] | None = None
    stable_cov = float(cov)
    stable_nll_rate = float("nan")
    stable_param_change = float("nan")

    def _window_accepts(hit: bool) -> bool:
        both_ok_history.append(int(hit))
        if len(both_ok_history) > stable_n:
            both_ok_history.pop(0)
        return len(both_ok_history) >= stable_n and sum(both_ok_history) >= min_hits

    use_cached = can_use_cached_estep(specs, use_testlet=use_testlet, est_cov=est_cov)
    cached_bundles: List = []
    base_weight: Optional[np.ndarray] = None
    if use_testlet:
        th0, th1, th2, weight = _quadrature(cov, K, use_testlet)
    else:
        th0, th1, th2, base_weight = _quadrature(0.0, K, use_testlet)
        weight = _fixed_gh_prior_weights(base_weight, th0, th1, cov)
    if use_cached:
        cached_bundles = build_cached_bundles(specs, th0, th1)
        if cached_bundles and _HAS_NUMBA:
            warmup_numba(cached_bundles[0].X.shape)

    while itertime < max_iter:
        params_old = [p.copy() for p in params]
        cov_old = float(cov)
        if use_cached:
            w, mml_LL = e_step_cached(
                specs, params, response_index, cached_bundles, weight
            )
            bundles = cached_bundles
        else:
            w, mml_LL, bundles = e_step(
                specs, params, response_index, th0, th1, weight, th2=th2
            )
        LL_list.append(mml_LL)
        theta_s_est, theta_h_est, theta_xi_est = _eap_from_w(w, th0, th1, th2)

        if est_cov and not use_testlet:
            cov = _update_cov_from_posterior(w, th0, th1, P)
            assert base_weight is not None
            weight = _fixed_gh_prior_weights(base_weight, th0, th1, cov)
            cov_list.append(float(cov))

        # Same convention as scrm: LL < 0, improvement => nll_rate > 0 small
        nll_old = LL_list[-2] if len(LL_list) > 1 else -1e50
        nll_rate = (nll_old - mml_LL) / nll_old if nll_old != 0 else 0.0
        last_nll_rate = float(nll_rate)

        if verbose:
            print(
                f"[mml_gh] iter={itertime:3d}  LL={mml_LL:.4f}  "
                f"nll_rate={nll_rate:.3e}  cov={cov:.3f}"
            )

        params = m_step_items(
            specs, params, bundles, w, response_index,
            maxiter=mstep_maxiter,
            th0=th0, th1=th1,
            method=mstep_method,
            num_threads=num_threads,
            backend=mstep_backend,
        )
        item_change = _param_change(params_old, params)
        rho_change = abs(float(cov) - float(cov_old)) if est_cov and not use_testlet else 0.0
        change = max(float(item_change), float(rho_change))
        change_list.append(change)
        item_change_list.append(float(item_change))
        rho_change_list.append(float(rho_change))
        last_param_change = float(change)
        if verbose:
            print(f"[mml_gh] iter={itertime:3d}  max|dparam|={change:.3e}")

        if accel != "none" and itertime >= accel_min_iter:
            def _eval_ll(p: Sequence[np.ndarray]) -> float:
                if use_cached:
                    _, ll = e_step_cached(
                        specs, p, response_index, cached_bundles, weight
                    )
                else:
                    _, ll, _ = e_step(
                        specs, p, response_index, th0, th1, weight, th2=th2
                    )
                return float(ll)

            if use_cached:
                _, ll_m = e_step_cached(
                    specs, params, response_index, cached_bundles, weight
                )
            else:
                _, ll_m, _ = e_step(
                    specs, params, response_index, th0, th1, weight, th2=th2
                )
            applied = False
            if accel == "ramsay" and param_hist:
                params_a, ll_a, ok = ramsay_step(
                    param_hist[-1], params, ll_m, _eval_ll, specs
                )
                if ok and ll_a > ll_m + 1e-6:
                    params = params_a
                    if use_cached:
                        w, mml_LL = e_step_cached(
                            specs, params, response_index, cached_bundles, weight
                        )
                    else:
                        w, mml_LL, _ = e_step(
                            specs, params, response_index, th0, th1, weight, th2=th2
                        )
                    LL_list[-1] = mml_LL
                    applied = True
            if applied:
                accel_count += 1
                if verbose:
                    print(f"[mml_gh] iter={itertime:3d}  accel={accel} LL={mml_LL:.4f}")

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
                            "EM finished by current-iteration parameter "
                            f"criterion after {itertime} iterations"
                        )
                    break
                itertime += 1
                continue
            if nll_rate < 0:
                params = params_old
                mml_LL = nll_old
                LL_list[-1] = mml_LL
                if est_cov and not use_testlet:
                    cov = float(cov_old)
                if require_both_criteria or parameter_change_only:
                    _window_accepts(False)
                    itertime += 1
                    continue
                stop_reason = "ll_revert"
                if verbose:
                    print(f"EM finished by LL revert at iter {itertime}")
                break
            both_ok = (
                np.isfinite(mml_LL)
                and nll_rate >= 0
                and nll_rate < tol_nll
                and change < tol_change
            )
            strict_hit = param_ok if parameter_change_only else both_ok
            if require_both_criteria or parameter_change_only:
                if strict_hit:
                    stable_params = _copy_params_list(params)
                    stable_cov = float(cov)
                    stable_nll_rate = float(nll_rate)
                    stable_param_change = float(change)
                if _window_accepts(strict_hit):
                    if stable_params is not None:
                        params = _copy_params_list(stable_params)
                        cov = float(stable_cov)
                        last_nll_rate = float(stable_nll_rate)
                        last_param_change = float(stable_param_change)
                    stop_reason = "param_stable" if parameter_change_only else "stable"
                    if verbose:
                        print(
                            f"EM finished by {stop_reason} criteria "
                            f"({min_hits}+ hits in window {stable_n}) at iter {itertime}"
                        )
                    break
            else:
                if change < tol_change:
                    stop_reason = "param_change"
                    if verbose:
                        print(
                            f"EM finished by param change at iter {itertime} "
                            f"(max|dparam|={change:.3e} < {tol_change:.3e})"
                        )
                    break
                if nll_rate < tol_nll:
                    stop_reason = "nll"
                    if verbose:
                        print(f"EM finished by NLL at iter {itertime}")
                    break

        itertime += 1
    else:
        stop_reason = "max_iter"
        if verbose:
            print(f"EM reached max_iter={max_iter}")

    # Final E-step evaluates the retained item parameters and correlation.
    if use_cached:
        w, mml_LL = e_step_cached(
            specs, params, response_index, cached_bundles, weight
        )
    else:
        w, mml_LL, _ = e_step(
            specs, params, response_index, th0, th1, weight, th2=th2
        )
    if LL_list:
        LL_list[-1] = mml_LL
    else:
        LL_list.append(mml_LL)
    theta_s_est, theta_h_est, theta_xi_est = _eap_from_w(w, th0, th1, th2)

    param_count = sum(sp.n_free() for sp in specs) + int(est_cov and not use_testlet)
    if stop_reason not in {"stable", "param_stable"}:
        last_param_change = float(change_list[-1]) if change_list else float("nan")
    # max_iter is never success; ll_revert with est_cov is unstable.
    if stop_reason == "max_iter":
        converged = False
    elif stop_reason == "ll_revert":
        converged = False
    else:
        converged = stop_reason in {"nll", "param_change", "stable", "param_stable"}
    modelfit = {
        "LogLik": mml_LL,
        "-2LL": -2 * mml_LL,
        "AIC": -2 * mml_LL + 2 * param_count,
        "BIC": -2 * mml_LL + np.log(P) * param_count,
        "CAIC": -2 * mml_LL + param_count * (np.log(P) + 1),
        "param_count": param_count,
        "converged": bool(converged),
        "stop_reason": stop_reason,
        "n_iter": int(itertime),
        "last_nll_rate": last_nll_rate,
        "last_param_change": last_param_change,
        "accel_count": int(accel_count),
        "accelerate": accel,
        "use_cached_estep": bool(use_cached),
        "stable_iter": int(stable_n),
        "stable_min_hits": int(min_hits),
        "require_both_criteria": bool(require_both_criteria),
        "parameter_change_only": bool(parameter_change_only),
        "rho_change_included": bool(est_cov and not use_testlet),
    }

    # SCRM-compatible raw pack when possible
    sparam, hparam = [], []
    for sp, beta in zip(specs, params):
        try:
            sp_, hp_ = sp.pack_scrm_like(beta)
            sparam.append(sp_)
            hparam.append(hp_)
        except NotImplementedError:
            sparam.append(beta.copy())
            hparam.append(np.array([]))

    out: Dict[str, Any] = {
        "params": params,
        "specs": specs,
        "model": specs[0].name if specs else model,
        "modelfit": modelfit,
        "cov_est": cov,
        "raw": (sparam, hparam, theta_s_est, theta_h_est, cov),
        "technical": {
            "LL_list": LL_list,
            "change_list": change_list,
            "cov_list": cov_list,
            "item_change_list": item_change_list,
            "rho_change_list": rho_change_list,
            "itertime": itertime,
            "use_testlet": use_testlet,
            "K": K,
            "stop_reason": stop_reason,
            "converged": bool(converged),
            "accelerate": accel,
            "accel_count": int(accel_count),
            "use_cached_estep": bool(use_cached),
            "stable_iter": int(stable_n),
            "stable_min_hits": int(min_hits),
            "require_both_criteria": bool(require_both_criteria),
            "parameter_change_only": bool(parameter_change_only),
            "rho_change_included": bool(est_cov and not use_testlet),
            "quadrature_mode": "fixed_nodes_reweighted_prior" if not use_testlet else "testlet",
            "rho_mstep": "expected_latent_logdensity" if est_cov and not use_testlet else "fixed",
        },
        "theta_s": theta_s_est,
        "theta_h": theta_h_est,
    }
    if use_testlet:
        out["theta_xi"] = theta_xi_est
        out["lambda_t"] = np.array(
            [float(beta[sp.lam_slice.start]) for sp, beta in zip(specs, params)]
        )
    return out
