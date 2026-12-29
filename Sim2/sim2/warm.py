"""Compile the numba kernels once, before any worker process is created.

Every ``@njit`` in the estimator stack uses ``cache=True``, so compilation results
are stored in ``NUMBA_CACHE_DIR`` and reused by later processes.  But the cache is
keyed by source and *signature*, and the very first process that needs a kernel has
to compile it while holding numba's cache lock.

On a laptop that is invisible.  On 192 cores it is not: if the pool starts cold,
dozens of workers reach the same kernel at the same instant, one compiles, and the
rest block on the lock (and on a networked cache directory that lock can even time
out).  The symptom is a mysterious multi-minute stall at the start of the run with
CPU near zero.

So: compile once here, in the parent, single-threaded, before ``run_pool`` spawns
anything.  Every worker then finds a warm cache and starts computing immediately.

Signatures depend on dtype and ndim only, never on array *shape*, so warming with a
small design (fewer quadrature points, one EM iteration) is enough.
"""
from __future__ import annotations

import os
import time
from typing import Dict

import numpy as np


def _tiny_design(n_items: int = 20):
    from sim2.dgp import homogeneous_design

    return homogeneous_design(n_items, 2, 4)


def _tiny_responses(P: int, n_items: int, n_states: int, seed: int = 12345) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_states, size=(P, n_items)).astype(np.int64)


def prewarm(*, verbose: bool = True, n_items: int = 20, P: int = 40) -> Dict[str, float]:
    """Warm every kernel the four estimated models touch. Returns per-model seconds.

    Any failure is swallowed and reported: a cold cache only costs time, it must
    never stop a run.  (If compilation is genuinely broken the first real task will
    fail loudly anyway.)
    """
    import paths  # noqa: F401  (vendored estimators on sys.path)

    timings: Dict[str, float] = {}
    m_design, n_design, state_design = _tiny_design(n_items)
    n_states = len(state_design[0])
    resp = _tiny_responses(P, n_items, n_states)

    from estimators.scrm_r.fit_ar import fit_scrm_r_ar
    from estimators.scrm_h.fit_ar import fit_scrm_h
    from estimators.scrm_r.fit_linear import fit_scrm_linear
    from estimators.scrm_r.fit_nrm2d_2stage import fit_nrm2d_unrestricted_2stage

    # ``fit_scrm_h`` takes a single ``mstep_maxiter`` while the scrm_r family takes
    # separate coarse/fine values, so the kwargs cannot be shared verbatim.
    common_r = dict(
        K_coarse=7, K_fine=7, coarse_to_fine=True,
        max_iter_coarse=1, max_iter_fine=1, max_iter_single=1,
        protect_coarse=1, protect_fine=0,
        mstep_maxiter_coarse=2, mstep_maxiter_fine=2,
        verbose=False, est_cov=False, cov_init=0.0,
    )
    common_h = dict(
        K_coarse=7, K_fine=7, coarse_to_fine=True,
        max_iter_coarse=1, max_iter_fine=1, max_iter_single=1,
        protect_coarse=1, protect_fine=0,
        mstep_maxiter=2,
        verbose=False, est_cov=False, cov_init=0.0,
    )

    jobs = {
        "SCRM": lambda: fit_scrm_r_ar(P, n_items, m_design, n_design, state_design, resp, **common_r),
        "SCRM-h": lambda: fit_scrm_h(P, n_items, m_design, n_design, state_design, resp, **common_h),
        "SCRM-Linear": lambda: fit_scrm_linear(P, n_items, m_design, n_design, state_design, resp, **common_r),
        "2D-NRM(unr)": lambda: fit_nrm2d_unrestricted_2stage(
            P, n_items, m_design, n_design, state_design, resp,
            K_coarse=7, K_fine=7, coarse_to_fine=True,
            max_iter_coarse=1, max_iter_fine=1, protect_coarse=1, protect_fine=0,
            mstep_maxiter_coarse=2, mstep_maxiter_fine=2,
            verbose=False, est_cov=False,
        ),
    }

    for name, fn in jobs.items():
        t0 = time.perf_counter()
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            timings[name] = float("nan")
            if verbose:
                print(f"  [warm] {name:14s} 预热失败（不影响使用）: "
                      f"{type(exc).__name__}: {str(exc)[:120]}", flush=True)
            continue
        timings[name] = time.perf_counter() - t0
        if verbose:
            print(f"  [warm] {name:14s} {timings[name]:6.2f}s", flush=True)

    if verbose:
        cache_dir = os.environ.get("NUMBA_CACHE_DIR", "(默认 __pycache__)")
        ok = sum(1 for v in timings.values() if v == v)
        print(f"  [warm] {ok}/{len(timings)} 个模型的内核已预热；缓存目录 {cache_dir}",
              flush=True)
    return timings


def cache_is_warm() -> bool:
    """True when a previous prewarm already populated the cache directory."""
    d = os.environ.get("NUMBA_CACHE_DIR")
    if not d or not os.path.isdir(d):
        return False
    for root, _dirs, files in os.walk(d):
        if any(f.endswith((".nbi", ".nbc")) for f in files):
            return True
    return False
