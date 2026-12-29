"""Per-replication disk layout, deterministic seeds, job lists, resume checks.

Tree (everything under ``output/``, which the archive ships back):

    output/raw/<nm>/kappa_s<..>_kappa_r<..>/rep0000/
        meta.json               stage="data", ok=1, seed, kappa, protocol id
        response_index.npy      (P, N) int16   raw chosen-state indices
        gamma_true.npy          (P,)   float64
        theta_true.npy          (P,)   float64
        param_true.npy          (N, K) attenuated item parameters (what generated it)
        param_full.npy          (N, K) un-attenuated draws (kappa = 1 version)
        fit_models.csv          one row per model (long format)
        theta_{model}.npy       (P, D) EAP scores, D = 2 (Python) or 1 (R/mirt)
        params_{model}.npy      (N, K) fitted item parameters

Item parameters are **stacked** into one (N, K) matrix instead of one file per
item: a homogeneous design gives every item the same parameter count, and 120
tiny files per replication is a file-count problem, not a byte problem.  See
``sim2/storage.py`` for the exact layout and the measurements behind it.

Every step is idempotent: a finished rep is skipped on rerun unless
``--no-resume`` is given.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

import config_sim2 as C
import paths
import protocol_sim2 as PR
from sim2 import storage


# --------------------------------------------------------------------------- seeds
def cell_seed(n: int, m: int, kappa_s: float, kappa_r: float, rep: int) -> int:
    """Deterministic 31-bit seed, stable across machines and Python versions.

    Uses blake2b over a text key instead of ``hash()`` (which is salted per
    process) or arithmetic over the float kappa (which collides once kappa can
    exceed 1).  Reordering KAPPA_CELLS does not change any existing seed.
    """
    key = (
        f"Sim2|{int(n)}|{int(m)}"
        f"|{C.kappa_tag(kappa_s)}|{C.kappa_tag(kappa_r)}|{int(rep)}"
    )
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % (2 ** 31 - 1)


# --------------------------------------------------------------------------- paths
def rep_dir(
    nm: Tuple[int, int] | str,
    kappa_s: float,
    kappa_r: float,
    rep: int,
    *,
    raw_root: Path | None = None,
) -> Path:
    root = Path(raw_root) if raw_root is not None else paths.RAW
    nm_tag = nm if isinstance(nm, str) else C.nm_tag(nm[0], nm[1])
    return (
        root
        / nm_tag
        / C.kappa_cell_tag(kappa_s, kappa_r)
        / f"rep{int(rep):04d}"
    )


def meta_path(rd: Path) -> Path:
    return Path(rd) / "meta.json"


def fit_meta_path(rd: Path) -> Path:
    return Path(rd) / "fit_meta.json"


def model_tag(model: str) -> str:
    """Filesystem-safe model tag: '2D-NRM(unr)' -> '2D-NRM_unr'."""
    return (
        str(model)
        .replace("(", "_")
        .replace(")", "")
        .replace("-", "-")
        .replace(" ", "")
    )


def model_json_path(rd: Path, model: str) -> Path:
    """Per-model result record.

    One file per (replication, model) is what makes model-level scheduling
    race-free: two workers fitting different models of the *same* replication
    write different files and never contend.  The per-replication
    ``fit_models.csv`` is derived later by ``sim2.summarize``.
    """
    return Path(rd) / f"fit_{model_tag(model)}.json"


def expected_fit_protocol(model: str) -> str:
    """Protocol tag a record for ``model`` must carry to be reusable.

    R models have their own tag (``|backend=r-mirt``) because their numbers do not
    depend on the Python kernel; everything else is tied to the kernel that ran it.
    """
    return PR.FIT_PROTOCOL_R if model in C.R_MODELS else PR.PROTOCOL_ID


def is_model_done(rd: Path, model: str, *, require_protocol: bool = True) -> bool:
    """A single (replication, model) is done when its record exists and says ok."""
    p = model_json_path(rd, model)
    if not p.is_file():
        return False
    rec = read_json(p)
    if not bool(rec.get("ok", 0)):
        return False
    if require_protocol and rec.get("protocol") != expected_fit_protocol(model):
        return False
    return True


def done_models(rd: Path, models: Sequence[str], *, require_protocol: bool = True) -> Tuple[str, ...]:
    """Which of ``models`` already have a valid record on disk."""
    return tuple(m for m in models if is_model_done(rd, m, require_protocol=require_protocol))


# --------------------------------------------------------------------------- meta
def read_json(p: Path) -> Dict[str, Any]:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def write_json(p: Path, obj: Dict[str, Any]) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


# --------------------------------------------------------------------------- resume
def is_data_done(rd: Path, *, require_protocol: bool = True) -> bool:
    """Data stage finished: the five arrays and a consistent meta are all present.

    ``require_protocol`` defaults to True now that the data protocol no longer
    contains the backend name: a rep generated by any numeric kernel (or none) is
    still valid data, so a change of backend never forces a regeneration, while a
    change of K/tol/M-step/rho setting does.
    """
    rd = Path(rd)
    if not all((rd / f).is_file() for f in storage.DATA_FILES):
        return False
    meta = read_json(meta_path(rd))
    if not bool(meta.get("ok", 0)):
        return False
    if require_protocol and meta.get("protocol") != PR.DATA_PROTOCOL_ID:
        return False
    n_expected = int(meta.get("N", C.N_ITEMS))
    k_expected = int(meta.get("param_len", 0))
    try:
        mat = np.load(rd / storage.PARAM_TRUE)
    except (OSError, ValueError):
        return False
    if mat.ndim != 2 or mat.shape[0] != n_expected:
        return False
    if k_expected and mat.shape[1] != k_expected:
        return False
    return True


def is_fit_done(rd: Path, models: Sequence[str] | None = None) -> bool:
    rd = Path(rd)
    if not is_data_done(rd):
        return False
    want = tuple(models) if models is not None else C.MODELS
    return all(is_model_done(rd, m) for m in want)


# --------------------------------------------------------------------------- jobs
def _cells(
    nm_cells: Iterable[Tuple[int, int]],
    kappa_cells: Iterable[Tuple[float, float]],
    reps: int,
) -> Iterable[Tuple[int, int, float, float, int]]:
    for n, m in nm_cells:
        for ks, kr in kappa_cells:
            for rep in range(int(reps)):
                yield int(n), int(m), float(ks), float(kr), int(rep)


def data_jobs(
    *,
    nm_cells: Iterable[Tuple[int, int]] = C.NM_CELLS,
    kappa_cells: Iterable[Tuple[float, float]] = C.KAPPA_CELLS,
    reps: int = C.R_REPS,
    resume: bool = True,
    raw_root: Path | None = None,
) -> List[Dict[str, Any]]:
    root = Path(raw_root) if raw_root is not None else paths.RAW
    jobs: List[Dict[str, Any]] = []
    for n, m, ks, kr, rep in _cells(nm_cells, kappa_cells, reps):
        rd = rep_dir((n, m), ks, kr, rep, raw_root=root)
        if resume and is_data_done(rd):
            continue
        jobs.append(
            {
                "n": n,
                "m": m,
                "nm": C.nm_tag(n, m),
                "kappa_s": ks,
                "kappa_r": kr,
                "rep": rep,
                "rep_dir": str(rd),
                "seed": cell_seed(n, m, ks, kr, rep),
            }
        )
    return jobs


def fit_tasks(
    *,
    nm_cells: Iterable[Tuple[int, int]] = C.NM_CELLS,
    kappa_cells: Iterable[Tuple[float, float]] = C.KAPPA_CELLS,
    reps: int = C.R_REPS,
    models: Sequence[str] = C.MODELS,
    resume: bool = True,
    raw_root: Path | None = None,
) -> List[Dict[str, Any]]:
    """One task per (replication, model).

    Splitting by model is what makes 192 cores usable: a whole replication costs
    90-120 s and is dominated by 2D-NRM, so scheduling replications would leave the
    machine half idle during the last wave.  Here each task costs 16-60 s and only
    one model is ever written by one worker.
    """
    root = Path(raw_root) if raw_root is not None else paths.RAW
    tasks: List[Dict[str, Any]] = []
    for n, m, ks, kr, rep in _cells(nm_cells, kappa_cells, reps):
        rd = rep_dir((n, m), ks, kr, rep, raw_root=root)
        if not is_data_done(rd):
            continue                      # data must exist before fitting
        for model in models:
            if resume and is_model_done(rd, model):
                continue
            tasks.append(
                {
                    "n": n,
                    "m": m,
                    "nm": C.nm_tag(n, m),
                    "kappa_s": ks,
                    "kappa_r": kr,
                    "rep": rep,
                    "rep_dir": str(rd),
                    "model": model,
                    "resume": bool(resume),
                }
            )
    return tasks


def fit_jobs(*args, **kwargs) -> List[Dict[str, Any]]:
    """Deprecated alias kept so older call sites keep working."""
    return fit_tasks(*args, **kwargs)


def count_expected_run(
    *,
    nm_cells: Iterable[Tuple[int, int]] = C.NM_CELLS,
    reps: int = C.R_REPS,
) -> Dict[str, int]:
    """Plan of *this* package run: only ``C.KAPPA_CELLS_RUN``, not the full grid."""
    return count_expected(nm_cells=nm_cells, kappa_cells=C.run_kappa_cells(), reps=reps)


def count_expected(
    *,
    nm_cells: Iterable[Tuple[int, int]] = C.NM_CELLS,
    kappa_cells: Iterable[Tuple[float, float]] = C.KAPPA_CELLS,
    reps: int = C.R_REPS,
) -> Dict[str, int]:
    nm = list(nm_cells)
    kc = list(kappa_cells)
    return {"nm": len(nm), "cells": len(kc), "reps": int(reps),
            "datasets": len(nm) * len(kc) * int(reps)}
