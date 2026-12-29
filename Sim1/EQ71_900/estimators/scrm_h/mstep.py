"""M-step: free-parameter L-BFGS-B + aggregated-Nku Numba/Numpy negQ."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize as optim

from estimators.scrm_h.lik_fast import (
    aggregate_Nku,
    negQ_and_grad_fast,
    negQ_and_grad_from_eta_jac_Nku,
    negQ_and_grad_numpy,
    negQ_grad_hess_fast,
    warmup as warmup_numba,
)
from estimators.scrm_h.reparam import FreeMap, build_freemap, free_bounds
from estimators.scrm_h.spec import ItemModelSpec

try:
    from estimators.scrm_h.reparam_ar import ACFreeMap, build_freemap_ar, free_bounds_ar
except ImportError:  # pragma: no cover
    ACFreeMap = None  # type: ignore

try:
    from estimators.scrm_r.reparam_within import WithinSFreeMap, free_bounds_within
except ImportError:  # pragma: no cover
    WithinSFreeMap = None  # type: ignore
    free_bounds_within = None  # type: ignore

try:
    from estimators.scrm_r.reparam_eps_s import RhoEpsSFreeMap, free_bounds_eps_s
except ImportError:  # pragma: no cover
    RhoEpsSFreeMap = None  # type: ignore
    free_bounds_eps_s = None  # type: ignore

try:
    from estimators.scrm_h.models_f import SCRM_hfFreeMap, free_bounds_l2f
except ImportError:  # pragma: no cover
    SCRM_hfFreeMap = None  # type: ignore
    free_bounds_l2f = None  # type: ignore


def _get_freemap(spec: ItemModelSpec):
    if hasattr(spec, "build_freemap"):
        return spec.build_freemap()
    return build_freemap(spec)


def _get_free_bounds(spec: ItemModelSpec, fmap):
    if ACFreeMap is not None and isinstance(fmap, ACFreeMap):
        return free_bounds_ar(spec, fmap)
    if WithinSFreeMap is not None and isinstance(fmap, WithinSFreeMap):
        return free_bounds_within(fmap)
    if RhoEpsSFreeMap is not None and isinstance(fmap, RhoEpsSFreeMap):
        return free_bounds_eps_s(fmap)
    if SCRM_hfFreeMap is not None and isinstance(fmap, SCRM_hfFreeMap):
        return free_bounds_l2f(fmap)
    if hasattr(spec, "free_bounds"):
        return spec.free_bounds()
    return free_bounds(spec, fmap)


def _nr_minimize_free(
    compute_qgh,
    u0: np.ndarray,
    fmap: FreeMap,
    maxiter: int = 12,
    ridge0: float = 1e-3,
    gtol: float = 1e-6,
    ftol: float = 1e-12,
    max_step: float = 2.0,
) -> np.ndarray:
    """
    Levenberg–damped Newton on free parameters for minimizing -Q.
    compute_qgh(u) -> (negQ, grad_u, hess_u).
    """
    u = np.asarray(u0, dtype=np.float64).copy()
    q, g, H = compute_qgh(u)
    ridge = float(ridge0)
    n = u.shape[0]
    I = np.eye(n, dtype=np.float64)

    for _ in range(int(maxiter)):
        gnorm = float(np.linalg.norm(g, ord=np.inf))
        if gnorm < gtol:
            break
        du = None
        for _try in range(10):
            try:
                du = np.linalg.solve(H + ridge * I, -g)
            except np.linalg.LinAlgError:
                ridge = max(10.0 * ridge, 1e-2)
                continue
            # cap step length (EM M-step stability)
            nrm = float(np.linalg.norm(du))
            if nrm > max_step:
                du = du * (max_step / nrm)
            if float(g @ du) < 0:
                break
            ridge = max(10.0 * ridge, 1e-2)
            du = None
        if du is None:
            du = -g / max(gnorm, 1e-12)
            nrm = float(np.linalg.norm(du))
            if nrm > max_step:
                du = du * (max_step / nrm)
            ridge = max(10.0 * ridge, 1e-2)

        step = 1.0
        accepted = False
        slope = float(g @ du)
        for _bt in range(16):
            u_new = u + step * du
            q_new, g_new, H_new = compute_qgh(u_new)
            if np.isfinite(q_new) and q_new <= q + 1e-4 * step * slope + 1e-12:
                u, q, g, H = u_new, q_new, g_new, H_new
                accepted = True
                ridge = max(ridge0, 0.25 * ridge)
                break
            step *= 0.5
        if not accepted:
            # gradient fallback with small step
            du_g = -g / max(gnorm, 1e-12)
            u = u + 0.1 * du_g
            q, g, H = compute_qgh(u)
            ridge = max(10.0 * ridge, 1e-2)
            continue
        if abs(q - q_new) < ftol * (1.0 + abs(q)) and gnorm < 10 * gtol:
            break
    return u

_NUMBA_READY = False


def _ensure_numba(X_shape: Tuple[int, int, int]) -> None:
    global _NUMBA_READY
    if not _NUMBA_READY:
        warmup_numba(X_shape)
        _NUMBA_READY = True


def _eval_cached(compute_fn):
    cache: Dict[str, Any] = {"beta": None, "q": None, "g": None}

    def _ensure(beta):
        beta = np.asarray(beta, dtype=np.float64)
        prev = cache["beta"]
        if prev is None or prev.shape != beta.shape or not np.array_equal(prev, beta):
            q, g = compute_fn(beta)
            cache["beta"] = beta.copy()
            cache["q"] = q
            cache["g"] = g
        return cache["q"], cache["g"]

    def fun(beta):
        return _ensure(beta)[0]

    def jac(beta):
        return _ensure(beta)[1]

    return fun, jac


def mstep_one(
    spec: ItemModelSpec,
    beta0: np.ndarray,
    bundle: DesignBundle,
    w: np.ndarray,
    response: np.ndarray,
    maxiter: int = 12,
    th0: Optional[np.ndarray] = None,
    th1: Optional[np.ndarray] = None,
    omega_ecm: bool = True,
    method: str = "lbfgs_free",
) -> np.ndarray:
    response = np.asarray(response, dtype=np.int64)
    is_omega = bool(getattr(spec, "design_depends_on_beta", False)) and hasattr(spec, "eta_and_jac")

    # SCRM_r-int: always use exact η(β) (ECM freeze of A,R was biased).
    if is_omega:
        if th0 is None or th1 is None:
            raise ValueError("omega M-step requires th0/th1")
        w = np.ascontiguousarray(w, dtype=np.float64)
        Nku = aggregate_Nku(w, response, spec.S)
        W = Nku.sum(axis=1)
        fmap = _get_freemap(spec)

        def compute_u(u):
            beta = fmap.embed(u)
            eta, jac = spec.eta_and_jac(th0, th1, beta)
            q, g = negQ_and_grad_from_eta_jac_Nku(eta, jac, Nku, W)
            if ACFreeMap is not None and isinstance(fmap, ACFreeMap):
                return q, fmap.chain_grad(g, u)
            if WithinSFreeMap is not None and isinstance(fmap, WithinSFreeMap):
                return q, fmap.chain_grad(g, u)
            if RhoEpsSFreeMap is not None and isinstance(fmap, RhoEpsSFreeMap):
                return q, fmap.chain_grad(g, u)
            if SCRM_hfFreeMap is not None and isinstance(fmap, SCRM_hfFreeMap):
                return q, fmap.chain_grad(g, u)
            return q, fmap.chain_grad(g)

        fun, jac_fn = _eval_cached(compute_u)
        res = optim.minimize(
            fun,
            fmap.extract(beta0),
            method="L-BFGS-B",
            jac=jac_fn,
            bounds=_get_free_bounds(spec, fmap),
            options={"maxiter": int(maxiter), "maxfun": max(20, 3 * int(maxiter)), "ftol": 1e-10},
        )
        beta = fmap.embed(np.asarray(res.x, dtype=np.float64))
        if hasattr(spec, "normalize_params"):
            beta = spec.normalize_params(beta)
        return beta

    X = np.ascontiguousarray(bundle.X, dtype=np.float64)
    offset = np.ascontiguousarray(bundle.offset, dtype=np.float64)
    w = np.ascontiguousarray(w, dtype=np.float64)
    S = X.shape[1]
    _ensure_numba(X.shape)

    # Aggregate once: removes P from every Q/grad evaluation
    Nku = aggregate_Nku(w, response, S)
    W = Nku.sum(axis=1)
    obs = np.einsum("ku,kur->r", Nku, X, optimize=True)

    def compute_full(beta):
        # Numba kernel preferred; numpy fallback available
        return negQ_and_grad_fast(beta, X, offset, Nku, W, obs, use_numba=True)

    if method == "slsqp":
        fun, jac_fn = _eval_cached(compute_full)
        res = optim.minimize(
            fun, np.asarray(beta0, dtype=np.float64), method="SLSQP", jac=jac_fn,
            bounds=spec.bounds(), constraints=spec.constraints(),
            options={"maxiter": int(maxiter), "ftol": 1e-10, "disp": False},
        )
        return np.asarray(res.x, dtype=np.float64)

    if method == "numpy":
        def compute_np(beta):
            return negQ_and_grad_numpy(X, offset, beta, Nku, W, obs)

        compute_full = compute_np

    fmap = _get_freemap(spec)
    u0 = fmap.extract(beta0)

    if method in ("nr_free", "newton", "nr"):
        # Damped Newton on free params. Default to few partial steps:
        # exact M-step NR tends to trap EM at inferior fixed points for SCRM_r.
        def compute_qgh(u):
            beta = fmap.embed(u)
            q, g, H = negQ_grad_hess_fast(beta, X, offset, Nku, W, obs)
            return q, fmap.chain_grad(g), fmap.chain_hess(H)

        u_hat = _nr_minimize_free(
            compute_qgh,
            u0,
            fmap,
            maxiter=max(1, int(maxiter)),
            ridge0=1.0,
            max_step=0.15,
        )
        beta = fmap.embed(u_hat)
        if hasattr(spec, "normalize_params"):
            beta = spec.normalize_params(beta)
        return beta

    if method in ("fisher_one", "fisher", "fs"):
        # One (or few) Fisher scoring steps: u ← u − (H+λI)^{-1} g.
        # Trial -Q checked with grad-only kernel (cheap). maxiter = #Fisher steps.
        n_steps = max(1, int(maxiter))
        u = u0.copy()
        ridge = 1.0
        I = np.eye(u.shape[0], dtype=np.float64)
        for _ in range(n_steps):
            beta = fmap.embed(u)
            q, g_full, H_full = negQ_grad_hess_fast(beta, X, offset, Nku, W, obs)
            g = fmap.chain_grad(g_full)
            H = fmap.chain_hess(H_full)
            gnorm = float(np.linalg.norm(g, ord=np.inf))
            if gnorm < 1e-8:
                break
            # Adaptive trust radius: large score early → shorter Fisher step
            max_step = float(min(0.35, 0.12 + 0.25 / (1.0 + 0.05 * gnorm)))
            du = None
            for _try in range(8):
                try:
                    du = np.linalg.solve(H + ridge * I, -g)
                except np.linalg.LinAlgError:
                    ridge = max(10.0 * ridge, 1e-2)
                    continue
                nrm = float(np.linalg.norm(du))
                if nrm > max_step:
                    du = du * (max_step / nrm)
                if float(g @ du) < 0:
                    break
                ridge = max(10.0 * ridge, 1e-2)
                du = None
            if du is None:
                du = -g / max(gnorm, 1e-12)
                nrm = float(np.linalg.norm(du))
                if nrm > max_step:
                    du = du * (max_step / nrm)
            # accept / half / tenth — Q via fast grad kernel only
            accepted = False
            for scale in (1.0, 0.5, 0.25, 0.1):
                u_trial = u + scale * du
                q_trial, _ = negQ_and_grad_fast(
                    fmap.embed(u_trial), X, offset, Nku, W, obs, use_numba=True
                )
                if np.isfinite(q_trial) and q_trial <= q + 1e-12:
                    u = u_trial
                    ridge = max(0.1, 0.5 * ridge)
                    accepted = True
                    break
            if not accepted:
                u = u + 0.05 * du
                ridge = max(ridge * 2.0, 1.0)
        beta = fmap.embed(u)
        if hasattr(spec, "normalize_params"):
            beta = spec.normalize_params(beta)
        return beta

    def compute_u(u):
        beta = fmap.embed(u)
        q, g = compute_full(beta)
        if ACFreeMap is not None and isinstance(fmap, ACFreeMap):
            return q, fmap.chain_grad(g, u)
        if WithinSFreeMap is not None and isinstance(fmap, WithinSFreeMap):
            return q, fmap.chain_grad(g, u)
        if RhoEpsSFreeMap is not None and isinstance(fmap, RhoEpsSFreeMap):
            return q, fmap.chain_grad(g, u)
        return q, fmap.chain_grad(g)

    fun, jac_fn = _eval_cached(compute_u)
    res = optim.minimize(
        fun,
        u0,
        method="L-BFGS-B",
        jac=jac_fn,
        bounds=_get_free_bounds(spec, fmap),
        options={"maxiter": int(maxiter), "maxfun": max(20, 3 * int(maxiter)), "ftol": 1e-10},
    )
    beta = fmap.embed(np.asarray(res.x, dtype=np.float64))
    if hasattr(spec, "normalize_params"):
        beta = spec.normalize_params(beta)
    return beta


def m_step_items(
    specs: Sequence[ItemModelSpec],
    params: Sequence[np.ndarray],
    bundles: Sequence[DesignBundle],
    w: np.ndarray,
    response_index: np.ndarray,
    maxiter: int = 12,
    th0: Optional[np.ndarray] = None,
    th1: Optional[np.ndarray] = None,
    omega_ecm: bool = True,
    method: str = "lbfgs_free",
    *,
    num_threads: int = 1,
    backend: str = "serial",
) -> List[np.ndarray]:
    """Sequential M-step over items (same pattern as SCRM-r ``_mstep_cached``)."""
    del num_threads, backend, omega_ecm  # kept for API compat; always serial
    out: List[np.ndarray] = []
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
                method=method,
            )
        )
    return out


# Back-compat alias
m_step_parallel = m_step_items
