"""Sim2 rerun package: fixed paths, no dependency on the parent project tree.

Everything the runners touch lives under ``PKG_ROOT`` so the directory can be
zipped and unpacked anywhere on the server.

Import order matters: this module pins BLAS/OpenMP to one thread per process
*before* numpy is allowed to load.  Every entry point must ``import paths``
first, otherwise the thread env vars are read too late and multi-process runs
oversubscribe the machine (visible as a huge ``sys`` time in ``time``).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent
VENDOR_DIR = PKG_ROOT / "scrm_pkg"          # vendored estimators, used as sys.path root
OUTPUT = Path(os.environ.get("SIM2_OUTPUT", PKG_ROOT / "output")).resolve()
RAW = OUTPUT / "raw"
TABLES = OUTPUT / "tables"
LOGS = OUTPUT / "logs"


def ensure_sys_path() -> None:
    """Make ``estimators.*`` importable from the vendored snapshot (always first)."""
    p = str(VENDOR_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)
    q = str(PKG_ROOT)
    if q not in sys.path:
        sys.path.insert(0, q)


def ensure_dirs() -> None:
    for d in (RAW, TABLES, LOGS):
        d.mkdir(parents=True, exist_ok=True)


ensure_sys_path()

# Pin BLAS/OpenMP to one thread before anything imports numpy.
try:
    import blas_guard  # type: ignore  # vendored, from scrm_pkg

    blas_guard.pin_blas_threads(force=True)
except Exception:  # noqa: BLE001  (never let env pinning block the run)
    for _k in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
    ):
        os.environ.setdefault(_k, "1")

# One shared numba cache directory.  Without this each worker writes its cache next
# to the source, and 176 workers compiling the same kernels concurrently is exactly
# the stall that ``sim2.warm`` exists to avoid.
os.environ.setdefault("NUMBA_CACHE_DIR", str(PKG_ROOT / ".numba_cache"))
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
try:
    Path(os.environ["NUMBA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
except OSError:
    pass
