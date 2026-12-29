"""Thread- and process-level guards.

The failure this module exists to prevent is the one that already bit this project
once: everything looks fine on a laptop, then on a 192-core host the cores sit idle
(or worse, thrash) because each worker quietly started its own BLAS thread pool.

Two independent guards:

1. ``pin_threads()`` — set every BLAS/OpenMP/numba thread variable to 1 before any
   numerical library is imported.  ``paths.py`` already calls this at import time;
   the worker initializer calls it again because a spawned child could in principle
   inherit a different environment.

2. ``thread_census()`` — read the truth from ``/proc/self/task`` rather than trusting
   environment variables.  A library can ignore ``OMP_NUM_THREADS``; the kernel's
   thread count cannot lie.

Nothing here changes any numerical result: thread count only affects scheduling.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
    "MKL_DYNAMIC": "FALSE",
    "KMP_BLOCKTIME": "0",
    "KMP_AFFINITY": "disabled",
    "OPENBLAS_MAIN_FREE": "1",
}


def pin_threads(force: bool = True) -> Dict[str, str]:
    """Force every thread-count variable to 1 (must run before numpy import)."""
    for k, v in THREAD_ENV.items():
        if force or k not in os.environ:
            os.environ[k] = v
    return {k: os.environ.get(k, "?") for k in THREAD_ENV}


def env_snapshot() -> Dict[str, str]:
    return {k: os.environ.get(k, "?") for k in THREAD_ENV}


def thread_census(pid: Optional[int] = None) -> int:
    """Actual number of OS threads in ``pid`` (default: this process)."""
    pid = os.getpid() if pid is None else int(pid)
    task_dir = Path(f"/proc/{pid}/task")
    try:
        return sum(1 for _ in task_dir.iterdir())
    except OSError:
        # macOS and other non-procfs systems: fall back to the interpreter's view
        import threading

        return threading.active_count()


def cpu_affinity() -> int:
    """How many CPUs this process may actually run on (respects cgroup/affinity)."""
    try:
        return len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        return os.cpu_count() or 4


def cgroup_cpu_quota() -> Optional[float]:
    """CPU quota from cgroup v2/v1, in units of CPUs.  ``None`` when unlimited.

    Relevant in containers: ``nproc`` can report 192 while the cgroup allows 16,
    which is a classic way to launch 16x too many workers.
    """
    # cgroup v2
    p = Path("/sys/fs/cgroup/cpu.max")
    if p.is_file():
        try:
            quota, period = p.read_text().split()[:2]
            if quota == "max":
                return None
            return float(quota) / float(period)
        except (OSError, ValueError):
            return None
    # cgroup v1
    q = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    r = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if q.is_file() and r.is_file():
        try:
            quota = float(q.read_text().strip())
            period = float(r.read_text().strip())
            if quota <= 0:
                return None
            return quota / period
        except (OSError, ValueError):
            return None
    return None


def effective_cpus() -> int:
    """The number of CPUs a worker-count decision should be based on."""
    n = cpu_affinity()
    quota = cgroup_cpu_quota()
    if quota is not None:
        n = min(n, max(1, int(quota)))
    return max(1, n)


def check_worker(expect_max_threads: int = 4) -> Dict[str, object]:
    """Worker-side assertion payload consumed by ``sim2/scheduler.py`` and tests.

    Returns a dict (never raises): a misconfigured worker only costs throughput, and
    killing a 40-hour run over it would be worse than logging it.
    """
    pin_threads(force=True)
    n_threads = thread_census()
    env = env_snapshot()
    bad_env = {k: v for k, v in env.items()
               if k.endswith("NUM_THREADS") and v != "1"}
    return {
        "pid": os.getpid(),
        "threads": n_threads,
        "threads_ok": n_threads <= expect_max_threads,
        "env": env,
        "env_bad": bad_env,
        "effective_cpus": effective_cpus(),
    }
