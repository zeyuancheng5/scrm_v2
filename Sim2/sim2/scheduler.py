"""Process-pool scheduling tuned for many-core machines (192 vCPU class).

Why this is not just ``ProcessPoolExecutor.map``:

1. **Task granularity.**  A whole replication costs roughly 90-120 s, split as
   2D-NRM ~58 s, SCRM-Linear ~30 s, SCRM ~17 s, SCRM-h ~16 s.  Scheduling whole
   replications means the last wave of workers is always stuck behind a 2D-NRM
   fit while 175 cores sit idle.  The unit of work here is therefore
   *one replication x one model*, which flattens the tail.
2. **Longest-processing-time first (LPT).**  With homogeneous-per-model costs and
   many more tasks than workers, starting the expensive models first is the
   standard 4/3-approximation rule for minimising makespan.  Ordering is applied
   before submission, so no runtime bookkeeping is needed.
3. **Bounded in-flight queue.**  At 3600 tasks the queue is trivial, but keeping
   at most ``2 x workers`` futures outstanding means a crashed worker cannot
   leave thousands of orphaned futures and memory stays flat.
4. **Crash detection.**  ``ProcessPoolExecutor`` raises ``BrokenProcessPool`` when
   a worker dies (OOM kills are a real risk at 192 workers).  We catch it, mark
   the in-flight tasks as *not done*, and rely on per-task resume to redo them on
   the next invocation instead of silently producing a hole in the results.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from typing import Any, Callable, Dict, List, Optional, Sequence

# Heaviest first.  Values come from the measured per-rep cost table
# (README_SERVER.md 4.4) and only control submission order, never the estimates.
#
# The three R models are ordered *after* the Python four on purpose: an R task is
# cheap (0.3–3 s for NRM/2-PL/GPCM on 20 items, versus 15–60 s for a 2-D EM fit)
# and it is the only kind of task that needs an R child process.  Submitting them
# last means the pool spends its tail on many tiny R tasks, which fills the last
# wave well, and the R children are started after the memory-heavy Python fits have
# already finished.
MODEL_COST_PRIORITY: Dict[str, int] = {
    "2D-NRM(unr)": 0,
    "SCRM-Linear": 1,
    "SCRM-h": 2,
    "SCRM": 3,
    "NRM": 4,
    "TF-GPCM": 5,
    "DI-2PL": 6,
}

DEFAULT_START_METHOD = os.environ.get("SIM2_START_METHOD", "spawn")


def start_method() -> str:
    """Start method for worker processes.

    ``spawn`` is the default and the reason is thread safety, not taste: the
    estimator stack pulls in numba plus a threaded BLAS, and forking a process
    whose BLAS/OpenMP runtime is already initialised is a documented way to
    deadlock or, worse, to inherit an unexpectedly multi-threaded BLAS.  ``spawn``
    costs one interpreter start per worker (~1.5 s, all in parallel) and removes
    that entire class of failure.  Override with ``SIM2_START_METHOD=fork`` only
    for measurement.
    """
    sm = (os.environ.get("SIM2_START_METHOD") or DEFAULT_START_METHOD).strip().lower()
    if sm not in ("spawn", "fork", "forkserver"):
        raise ValueError(f"unknown SIM2_START_METHOD {sm!r}")

    # ``spawn`` has to re-import the ``__main__`` module in every child, which is
    # impossible when the entry point is a string (``python -c`` or a heredoc).
    # Fall back to ``fork`` so ad-hoc scripts still run, with a visible warning
    # instead of a confusing FileNotFoundError in a worker.
    if sm in ("spawn", "forkserver"):
        import sys

        main_mod = sys.modules.get("__main__")
        if getattr(main_mod, "__file__", None) is None:
            print(
                "[scheduler] 当前入口没有文件路径（python -c / heredoc），"
                f"spawn 无法工作，自动退回 fork。正式运行请用 run_*.sh 或 .py 文件。",
                flush=True,
            )
            return "fork"
    return sm


def lpt_sort(tasks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Order tasks heaviest-model-first, then by cell, then by replication."""
    def key(t: Dict[str, Any]):
        return (
            MODEL_COST_PRIORITY.get(str(t.get("model")), 9),
            str(t.get("nm", "")),
            float(t.get("kappa_s", 0.0)),
            float(t.get("kappa_r", 0.0)),
            int(t.get("rep", 0)),
        )

    return sorted(tasks, key=key)


def _worker_init() -> None:
    """Runs inside every worker before any task: pin BLAS, verify, warm import."""
    import paths  # noqa: F401  (vendored estimators on sys.path)
    try:
        import blas_guard  # type: ignore

        blas_guard.pin_blas_threads(force=True)
    except Exception:  # noqa: BLE001
        pass
    try:
        from sim2.guards import pin_threads

        pin_threads(force=True)
    except Exception:  # noqa: BLE001
        pass
    # Import the estimator stack once here so the first real task is not charged
    # for it, and so a broken install fails at pool start rather than mid-run.
    import estimators.scrm_r  # noqa: F401
    import estimators.scrm_h  # noqa: F401


def worker_diagnostics() -> Dict[str, Any]:
    """Thread/env facts about *this* process, for the server test battery.

    Never raises: a misconfigured worker costs throughput, not correctness.
    """
    import paths  # noqa: F401,F811
    try:
        from sim2.guards import check_worker

        return check_worker()
    except Exception:  # noqa: BLE001
        return {"pid": os.getpid(), "threads": -1, "threads_ok": False,
                "env": {}, "env_bad": {}, "effective_cpus": physical_core_hint()}


def run_pool(
    tasks: List[Dict[str, Any]],
    fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    *,
    n_workers: int,
    on_result: Optional[Callable[[Dict[str, Any]], None]] = None,
    max_in_flight_factor: int = 2,
    sort_lpt: bool = True,
    label: str = "sim2",
) -> Dict[str, Any]:
    """Run ``fn`` over ``tasks`` with a bounded, dynamically scheduled pool.

    Returns a dict with ``results`` (successful/returned records), ``crashed``
    (tasks that were in flight when the pool broke, and therefore were never
    written to disk) and ``wall`` seconds.
    """
    tasks = lpt_sort(tasks) if sort_lpt else list(tasks)
    if not tasks:
        return {"results": [], "crashed": [], "wall": 0.0, "n_workers": 0}

    nw = max(1, int(n_workers))
    t0 = time.perf_counter()

    # ---- serial path: identical semantics, used for selftests and debugging ---
    if nw == 1 or len(tasks) == 1:
        results: List[Dict[str, Any]] = []
        for t in tasks:
            r = fn(t)
            results.append(r)
            if on_result is not None:
                on_result(r)
        return {"results": results, "crashed": [],
                "wall": time.perf_counter() - t0, "n_workers": nw}

    import multiprocessing as mp

    # apply_asyncio is False; use the plain context so ProcessPoolExecutor takes
    # our start method verbatim.
    ctx = mp.get_context(start_method())

    results = []
    crashed: List[Dict[str, Any]] = []
    in_flight: Dict[Any, Dict[str, Any]] = {}
    it = iter(tasks)
    exhausted = False
    cap = max(1, nw * int(max_in_flight_factor))

    try:
        with ProcessPoolExecutor(
            max_workers=nw, mp_context=ctx, initializer=_worker_init
        ) as ex:
            # prime the queue
            while not exhausted and len(in_flight) < cap:
                try:
                    t = next(it)
                except StopIteration:
                    exhausted = True
                    break
                in_flight[ex.submit(fn, t)] = t

            while in_flight:
                done, _ = wait(list(in_flight), return_when=FIRST_COMPLETED)
                for fut in done:
                    task = in_flight.pop(fut)
                    try:
                        r = fut.result()
                    except Exception as exc:  # noqa: BLE001
                        # A single bad task must not kill a 40-hour run.
                        r = {
                            "ok": 0,
                            "error": f"{type(exc).__name__}: {exc}"[:400],
                            "rep_dir": task.get("rep_dir"),
                            "nm": task.get("nm"),
                            "model": task.get("model"),
                            "kappa_s": task.get("kappa_s"),
                            "kappa_r": task.get("kappa_r"),
                            "rep": task.get("rep"),
                        }
                    results.append(r)
                    if on_result is not None:
                        on_result(r)

                while not exhausted and len(in_flight) < cap:
                    try:
                        t = next(it)
                    except StopIteration:
                        exhausted = True
                        break
                    in_flight[ex.submit(fn, t)] = t
    except Exception as exc:  # noqa: BLE001  e.g. BrokenProcessPool after an OOM kill
        crashed = list(in_flight.values())
        print(
            f"[{label}] 进程池异常中止：{type(exc).__name__}: {str(exc)[:300]}\n"
            f"[{label}] 有 {len(crashed)} 个任务未落盘。重跑同一条命令即可补上"
            f"（每个任务独立断点续跑）。",
            flush=True,
        )

    return {
        "results": results,
        "crashed": crashed,
        "wall": time.perf_counter() - t0,
        "n_workers": nw,
    }


# --------------------------------------------------------------------------- misc
def physical_core_hint() -> int:
    """Best-effort count of CPUs this process may actually run on."""
    try:
        from sim2.guards import effective_cpus

        return effective_cpus()
    except Exception:  # noqa: BLE001
        try:
            return len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
        except (AttributeError, OSError):
            return os.cpu_count() or 4


def default_workers(reserve: int = 16, cap: int = 176) -> int:
    """Conservative default, identical to the logic in ``final_env.sh``.

    Big box (192 vCPU) -> 176, i.e. leave 16 cores for the OS, page cache and result
    writing.  Mid-size -> all but two.  Tiny -> single process.  ``SIM2_WORKERS``
    always overrides, and the server test battery measures whether the default is
    actually the fastest choice.
    """
    n = physical_core_hint()
    if n <= 1:
        return 1
    if n > 32:
        return max(1, min(cap, n - reserve))
    if n > 6:
        return max(1, n - 2)
    return 1
