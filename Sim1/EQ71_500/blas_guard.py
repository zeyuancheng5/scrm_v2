"""
Pin BLAS / OpenMP to one thread per process.

Import this module before numpy (directly or via ``paths`` / package ``__init__``).
Safe to import multiple times; always forces thread env vars.
"""
from __future__ import annotations

import os

_BLAS_ENV: dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "MKL_DYNAMIC": "FALSE",
    "KMP_BLOCKTIME": "0",
    "KMP_AFFINITY": "disabled",
    "OPENBLAS_MAIN_FREE": "1",
}


def pin_blas_threads(*, force: bool = True) -> None:
    """Set BLAS/OpenMP thread env vars (call before importing numpy)."""
    for key, val in _BLAS_ENV.items():
        if force or key not in os.environ:
            os.environ[key] = val


def blas_env_snapshot() -> dict[str, str]:
    """Current thread-related env vars (for diagnostics)."""
    keys = tuple(_BLAS_ENV) + ("SIM_WORKERS",)
    return {k: os.environ.get(k, "?") for k in keys}


# Pin on first import anywhere in the process.
pin_blas_threads(force=True)
