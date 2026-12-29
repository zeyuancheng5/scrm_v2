"""Process-pool driver, worker-count resolution and progress logging."""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


def bind_blas_single_thread() -> None:
    """Pin BLAS/OpenMP to one thread (the vendored guard does this on import)."""
    import paths  # noqa: F401
    import blas_guard  # type: ignore

    blas_guard.pin_blas_threads(force=True)


def _pool_init() -> None:
    import paths  # noqa: F401,F811
    import blas_guard  # type: ignore

    blas_guard.pin_blas_threads(force=True)


def worker_count(requested: int = 0, *, default: int = 1) -> int:
    """Resolve worker count: ``SIM2_WORKERS`` env > explicit value > default."""
    env = os.environ.get("SIM2_WORKERS", "").strip()
    if env.isdigit():
        return max(1, int(env))
    if int(requested) > 0:
        return max(1, int(requested))
    return max(1, int(default))


def cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        return os.cpu_count() or 4


def run_parallel(
    jobs: List[Dict[str, Any]],
    fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    *,
    max_workers: int,
    on_result: Optional[Callable[[Dict[str, Any]], None]] = None,
    label: str = "sim2",
) -> List[Dict[str, Any]]:
    """Map ``fn`` over ``jobs``; falls back to serial when ``max_workers <= 1``."""
    results: List[Dict[str, Any]] = []
    if not jobs:
        return results
    if max_workers <= 1 or len(jobs) == 1:
        for j in jobs:
            r = fn(j)
            results.append(r)
            if on_result is not None:
                on_result(r)
        return results

    with ProcessPoolExecutor(max_workers=max_workers, initializer=_pool_init) as ex:
        futures = {ex.submit(fn, j): j for j in jobs}
        for fut in as_completed(futures):
            job = futures[fut]
            try:
                r = fut.result()
            except Exception as exc:  # noqa: BLE001  (a crashed worker must not kill the run)
                r = {
                    "ok": 0,
                    "error": f"{type(exc).__name__}: {exc}"[:500],
                    "rep_dir": job.get("rep_dir"),
                    "rep": job.get("rep"),
                    "kappa_s": job.get("kappa_s"),
                    "kappa_r": job.get("kappa_r"),
                    "nm": job.get("nm"),
                }
            results.append(r)
            if on_result is not None:
                on_result(r)
    return results


class ProgressReporter:
    """Line-based progress log (one line per finished rep) plus console summary."""

    # Fallback per-task cost (seconds) used only for models that have not
    # finished a single task yet.  Values come from the measured cost table in
    # RUN_FULL_PINNED.md.  They never influence the estimates, only the ETA text.
    DEFAULT_MODEL_SEC: Dict[str, float] = {
        "2D-NRM(unr)": 245.0,
        "SCRM-Linear": 60.0,
        "SCRM-h": 32.0,
        "SCRM": 34.0,
        "NRM": 3.0,
        "TF-GPCM": 2.0,
        "DI-2PL": 1.0,
    }

    def __init__(self, name: str, total: int, *, log_path: Optional[Path] = None,
                 n_workers: int = 1, tasks: Optional[List[Dict[str, Any]]] = None):
        self.name = name
        self.total = int(total)
        self.done = 0
        self.failed = 0
        self.n_workers = max(1, int(n_workers))
        # ETA must be cost-weighted, not a single average: the seven models
        # differ by two orders of magnitude (2D-NRM ~245 s vs DI-2PL ~1 s).  An
        # average over finished tasks therefore predicts nonsense whenever the
        # task order groups one model at a time, which is exactly what the LPT
        # ordering does.  So we track per-model mean cost and keep a live count
        # of what is still pending.
        self.pending: Dict[str, int] = {}
        self.sec_sum: Dict[str, float] = {}
        self.sec_n: Dict[str, int] = {}
        # Sum of the *predicted* per-task costs of the tasks already finished.
        # Used only to calibrate the ETA against the clock actually observed.
        self.pred_done_work: float = 0.0
        if tasks:
            for t in tasks:
                key = str(t.get("model", "?"))
                self.pending[key] = self.pending.get(key, 0) + 1
        self.t0 = time.perf_counter()
        self.log_path = Path(log_path) if log_path is not None else None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text("", encoding="utf-8")

    def _mean_sec(self, model: str) -> float:
        n = self.sec_n.get(model, 0)
        if n > 0:
            return self.sec_sum[model] / n
        return float(self.DEFAULT_MODEL_SEC.get(model, 30.0))

    def _calibration(self) -> float:
        """Observed / predicted wall clock for the work already finished.

        ``_mean_sec`` is a per-task cost measured *under concurrency*, so
        ``predicted_done / n_workers`` is the wall clock the finished work should
        have taken.  Dividing the observed elapsed by it gives one scalar that
        absorbs every error we cannot predict from inside the process: a wrong
        DEFAULT_MODEL_SEC, cache contention that changes with the mix of models
        in flight, a node that is down-clocked, or a worker count that does not
        match the core count.  Clamped so a wildly wrong early sample cannot make
        the display useless.
        """
        if self.pred_done_work <= 0.0 or self.done <= 0:
            return 1.0
        elapsed = max(time.perf_counter() - self.t0, 1e-9)
        predicted = self.pred_done_work / self.n_workers
        return float(min(max(elapsed / max(predicted, 1e-9), 0.2), 5.0))

    def _eta_sec(self) -> float:
        """Remaining wall clock = (pending cost per model) / n_workers, calibrated."""
        if not self.pending:
            # No task list was supplied: fall back to the aggregate throughput,
            # which is already parallel, so it must NOT be multiplied again.
            elapsed = max(time.perf_counter() - self.t0, 1e-9)
            rate = self.done / elapsed
            return (self.total - self.done) / max(rate, 1e-9)
        work = sum(cnt * self._mean_sec(m) for m, cnt in self.pending.items() if cnt > 0)
        return work / self.n_workers * self._calibration()

    def note(self, rec: Dict[str, Any]) -> None:
        self.done += 1
        ok = bool(rec.get("ok", 0))
        if not ok:
            self.failed += 1
        elapsed = time.perf_counter() - self.t0
        sec_val = rec.get("runtime_sec", rec.get("sec_gen", rec.get("sec")))
        model = str(rec.get("model", ""))
        if model in self.pending and self.pending[model] > 0:
            self.pending[model] -= 1
        if sec_val is not None:
            # A failed task's runtime is not representative of a good one.
            if ok:
                self.sec_sum[model] = self.sec_sum.get(model, 0.0) + float(sec_val)
                self.sec_n[model] = self.sec_n.get(model, 0) + 1
                # Predicted cost snapshot for the calibration ratio; taken before
                # this task's own runtime joins the running mean.
                self.pred_done_work += self._mean_sec(model)
            sec_txt = f"sec={float(sec_val):.1f}"
        else:
            sec_txt = ""
        eta = self._eta_sec()
        pct = 100.0 * self.done / max(self.total, 1)
        line = (
            f"[{self.name}] {self.done}/{self.total} ({pct:5.1f}%) "
            f"ok={self.done - self.failed} fail={self.failed} "
            f"elapsed={elapsed:7.1f}s eta={eta:7.1f}s :: "
            f"{rec.get('model', '?')} {rec.get('nm', '?')} "
            f"k=({rec.get('kappa_s', '?')},{rec.get('kappa_r', '?')}) "
            f"rep={rec.get('rep', '?')} "
            + sec_txt
        )
        if not ok:
            line += f" ERROR={rec.get('error', 'unknown')[:200]}"
        print(line, flush=True)
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def finish(self, where: str = "") -> None:
        elapsed = time.perf_counter() - self.t0
        msg = (
            f"[{self.name}] finished done={self.done} failed={self.failed} "
            f"elapsed={elapsed:.1f}s {where}"
        )
        print(msg, flush=True)
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(msg + "\n")


def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr, flush=True)
