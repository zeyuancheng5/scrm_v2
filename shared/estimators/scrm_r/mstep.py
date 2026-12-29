"""M-step: free-parameter L-BFGS-B + aggregated-Nku Numba/Numpy negQ."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import optimize as optim

from estimators.scrm_r.lik_fast import (
    aggregate_Nku,
    negQ_and_grad_fast,
    negQ_and_grad_from_eta_jac_Nku,
    warmup as warmup_numba,
)
from estimators.scrm_r.reparam import FreeMap, build_freemap, free_bounds
from estimators.scrm_r.spec import DesignBundle, ItemModelSpec

try:
    from estimators.scrm_r.reparam_ar import (
        ARFreeMap,
        build_freemap_ar,
        free_bounds_ar,
        free_bounds_ar_r_soft,
        hinge_penalty_on_u,
    )
except ImportError:  # pragma: no cover
    ARFreeMap = None  # type: ignore
    free_bounds_ar_r_soft = None  # type: ignore
    hinge_penalty_on_u = None  # type: ignore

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
    from estimators.scrm_r.reparam_srm import RhoESFreeMap, free_bounds_srm
except ImportError:  # pragma: no cover
    RhoESFreeMap = None  # type: ignore
    free_bounds_srm = None  # type: ignore

try:
    from estimators.scrm_r.reparam_arc import ARcFreeMap, free_bounds_arc
except ImportError:  # pragma: no cover
    ARcFreeMap = None  # type: ignore
    free_bounds_arc = None  # type: ignore

try:
    from estimators.scrm_r.reparam_tree import TreeFreeMap, free_bounds_tree
except ImportError:  # pragma: no cover
    TreeFreeMap = None  # type: ignore
    free_bounds_tree = None  # type: ignore

try:
    from estimators.scrm_r.reparam_irtree import IRTreeFreeMap, free_bounds_irtree
except ImportError:  # pragma: no cover
    IRTreeFreeMap = None  # type: ignore
    free_bounds_irtree = None  # type: ignore

try:
    from estimators.scrm_r.reparam_ar_int import (
        ARIntFreeMap,
        free_bounds_ar_int,
        free_bounds_ar_int_r_soft,
    )
except ImportError:  # pragma: no cover
    ARIntFreeMap = None  # type: ignore
    free_bounds_ar_int = None  # type: ignore
    free_bounds_ar_int_r_soft = None  # type: ignore


def _get_freemap(spec: ItemModelSpec):
    if hasattr(spec, "build_freemap"):
        return spec.build_freemap()
    return build_freemap(spec)


def _get_free_bounds(spec: ItemModelSpec, fmap):
    # ARInt before AR (subclass)
    if ARIntFreeMap is not None and isinstance(fmap, ARIntFreeMap):
        lam = float(getattr(spec, "r_soft_lambda", 0.0))
        if lam > 0.0 and free_bounds_ar_int_r_soft is not None:
            return free_bounds_ar_int_r_soft(spec, fmap)
        return free_bounds_ar_int(spec, fmap)
    if ARFreeMap is not None and isinstance(fmap, ARFreeMap):
        lam = float(getattr(spec, "r_soft_lambda", 0.0))
        if lam > 0.0 and free_bounds_ar_r_soft is not None:
            return free_bounds_ar_r_soft(spec, fmap)
        return free_bounds_ar(spec, fmap)
    if WithinSFreeMap is not None and isinstance(fmap, WithinSFreeMap):
        return free_bounds_within(fmap)
    if RhoEpsSFreeMap is not None and isinstance(fmap, RhoEpsSFreeMap):
        return free_bounds_eps_s(fmap)
    if RhoESFreeMap is not None and isinstance(fmap, RhoESFreeMap):
        return free_bounds_srm(fmap)
    if ARcFreeMap is not None and isinstance(fmap, ARcFreeMap):
        return free_bounds_arc(fmap)
    if TreeFreeMap is not None and isinstance(fmap, TreeFreeMap):
        return free_bounds_tree(spec, fmap)
    if IRTreeFreeMap is not None and isinstance(fmap, IRTreeFreeMap):
        return free_bounds_irtree(spec, fmap)
    return free_bounds(spec, fmap)


def _chain_grad(fmap, g, u):
    if ARIntFreeMap is not None and isinstance(fmap, ARIntFreeMap):
        return fmap.chain_grad(g, u)
    if ARFreeMap is not None and isinstance(fmap, ARFreeMap):
        return fmap.chain_grad(g, u)
    if WithinSFreeMap is not None and isinstance(fmap, WithinSFreeMap):
        return fmap.chain_grad(g, u)
    if RhoEpsSFreeMap is not None and isinstance(fmap, RhoEpsSFreeMap):
        return fmap.chain_grad(g, u)
    if RhoESFreeMap is not None and isinstance(fmap, RhoESFreeMap):
        return fmap.chain_grad(g, u)
    if ARcFreeMap is not None and isinstance(fmap, ARcFreeMap):
        return fmap.chain_grad(g, u)
    if TreeFreeMap is not None and isinstance(fmap, TreeFreeMap):
        return fmap.chain_grad(g, u)
    if IRTreeFreeMap is not None and isinstance(fmap, IRTreeFreeMap):
        return fmap.chain_grad(g, u)
    return fmap.chain_grad(g)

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


def _mstep_u_objective(u, fmap, spec, q, g, weight_sum: float):
    """Likelihood Q part + optional hinge-square MAP prior on R increments."""
    g_u = _chain_grad(fmap, g, u)
    if (
        hinge_penalty_on_u is not None
        and ARFreeMap is not None
        and isinstance(fmap, ARFreeMap)
        and float(getattr(spec, "r_soft_lambda", 0.0)) > 0.0
    ):
        pen, g_pen = hinge_penalty_on_u(u, fmap, spec, weight_sum)
        return q + pen, g_u + g_pen
    return q, g_u


def mstep_one(
    spec: ItemModelSpec,
    beta0: np.ndarray,
    bundle: DesignBundle,
    w: np.ndarray,
    response: np.ndarray,
    maxiter: int = 12,
    method: str = "lbfgs_free",
    th0: Optional[np.ndarray] = None,
    th1: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Partial M-step on free parameters (default L-BFGS-B)."""
    del method  # only lbfgs_free in this package
    response = np.asarray(response, dtype=np.int64)
    w = np.ascontiguousarray(w, dtype=np.float64)
    is_nl = bool(getattr(spec, "design_depends_on_beta", False)) and hasattr(
        spec, "eta_and_jac"
    )

    if is_nl:
        if th0 is None or th1 is None:
            raise ValueError("nonlinear M-step requires th0/th1")
        Nku = aggregate_Nku(w, response, spec.S)
        W = Nku.sum(axis=1)
        w_sum = float(Nku.sum())
        fmap = _get_freemap(spec)

        def compute_u(u):
            beta = fmap.embed(u)
            eta, jac = spec.eta_and_jac(th0, th1, beta)
            q, g = negQ_and_grad_from_eta_jac_Nku(eta, jac, Nku, W)
            return _mstep_u_objective(u, fmap, spec, q, g, w_sum)

        fun, jac_fn = _eval_cached(compute_u)
        res = optim.minimize(
            fun,
            fmap.extract(beta0),
            method="L-BFGS-B",
            jac=jac_fn,
            bounds=_get_free_bounds(spec, fmap),
            options={
                "maxiter": int(maxiter),
                "maxfun": max(20, 3 * int(maxiter)),
                "ftol": 1e-10,
                "gtol": 1e-5,
            },
        )
        beta = fmap.embed(np.asarray(res.x, dtype=np.float64))
        if hasattr(spec, "normalize_params"):
            beta = spec.normalize_params(beta)
        return beta

    X = np.ascontiguousarray(bundle.X, dtype=np.float64)
    offset = np.ascontiguousarray(bundle.offset, dtype=np.float64)
    S = X.shape[1]
    _ensure_numba(X.shape)

    Nku = aggregate_Nku(w, response, S)
    W = Nku.sum(axis=1)
    w_sum = float(Nku.sum())
    obs = np.einsum("ku,kur->r", Nku, X, optimize=True)

    def compute_full(beta):
        return negQ_and_grad_fast(beta, X, offset, Nku, W, obs, use_numba=True)

    fmap = _get_freemap(spec)
    u0 = fmap.extract(beta0)

    def compute_u(u):
        beta = fmap.embed(u)
        q, g = compute_full(beta)
        return _mstep_u_objective(u, fmap, spec, q, g, w_sum)

    fun, jac_fn = _eval_cached(compute_u)
    res = optim.minimize(
        fun,
        u0,
        method="L-BFGS-B",
        jac=jac_fn,
        bounds=_get_free_bounds(spec, fmap),
        options={
            "maxiter": int(maxiter),
            "maxfun": max(20, 3 * int(maxiter)),
            "ftol": 1e-10,
            "gtol": 1e-5,
        },
    )
    beta = fmap.embed(np.asarray(res.x, dtype=np.float64))
    if hasattr(spec, "normalize_params"):
        beta = spec.normalize_params(beta)
    return beta
