"""Parallel execution helpers."""
from __future__ import annotations

import os
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Callable, Iterable, List, Optional, TypeVar

import blas_guard

T = TypeVar("T")
R = TypeVar("R")


def bind_blas_single_thread(*, force: bool = False) -> None:
    """Pin BLAS to 1 thread per process (call before heavy numpy work)."""
    blas_guard.pin_blas_threads(force=force)


def _pool_worker_init() -> None:
    """Process-pool entry: re-pin BLAS before any worker imports numpy."""
    blas_guard.pin_blas_threads(force=True)


def worker_count(requested: int = 0, *, default: int = 1) -> int:
    """
    Resolve worker count.

    Priority: SIM_WORKERS env > explicit ``requested`` > ``default``.
    """
    env = os.environ.get("SIM_WORKERS", "").strip()
    if env.isdigit():
        return max(1, int(env))
    if requested > 0:
        return requested
    return max(1, default)


def warn_fit_parallelism(n_workers: int, *, label: str = "") -> None:
    """Warn when fit-heavy jobs use many workers without BLAS already pinned."""
    cpus = os.cpu_count() or 1
    tag = f"{label} " if label else ""
    if n_workers > cpus:
        warnings.warn(
            f"{tag}workers={n_workers} exceeds cpu_count={cpus}; jobs will queue",
            stacklevel=2,
        )


def run_parallel(
    jobs: Iterable[T],
    worker_fn: Callable[[T], R],
    *,
    max_workers: int = 0,
    default_workers: int = 1,
    desc: str = "",
    on_result: Optional[Callable[[R], None]] = None,
) -> List[R]:
    jobs = list(jobs)
    if not jobs:
        return []
    bind_blas_single_thread(force=True)
    nw = worker_count(max_workers, default=default_workers)
    print(
        f"[parallel] {desc} jobs={len(jobs)} workers={nw} "
        f"(BLAS threads pinned to 1 per worker)",
        flush=True,
    )
    out: List[Optional[R]] = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=nw, initializer=_pool_worker_init) as ex:
        fmap = {ex.submit(worker_fn, j): i for i, j in enumerate(jobs)}
        done = 0
        for fut in as_completed(fmap):
            i = fmap[fut]
            result = fut.result()
            out[i] = result
            done += 1
            if on_result is not None:
                on_result(result)
            if done % max(1, len(jobs) // 20) == 0 or done == len(jobs):
                print(f"[parallel] {desc} {done}/{len(jobs)}", flush=True)
    return [r for r in out if r is not None]
