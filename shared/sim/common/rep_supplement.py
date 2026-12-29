"""Supplement simulation reps until each cell has enough valid replicates."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple

RepValidFn = Callable[[dict[str, Any]], bool]


def count_valid_in_dirs(rep_dirs: Iterable[Path], valid_fn: RepValidFn) -> Tuple[int, int]:
    """Return (n_valid, max_rep_index) among rep dirs with meta.json."""
    n_valid = 0
    max_rep = -1
    for rd in rep_dirs:
        mp = rd / "meta.json"
        if not mp.exists():
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        rep = int(meta.get("rep", -1))
        max_rep = max(max_rep, rep)
        if valid_fn(meta):
            n_valid += 1
    return n_valid, max_rep


def supplement_rep_jobs(
    cells: Sequence[Dict[str, Any]],
    *,
    cell_rep_dir: Callable[[Dict[str, Any]], Path],
    target_r: int,
    valid_fn: RepValidFn,
    make_job: Callable[[Dict[str, Any], int], Dict[str, Any]],
    max_rounds: int = 20,
) -> List[Dict[str, Any]]:
    """
    Build extra jobs so each cell reaches ``target_r`` valid reps.

    ``cells`` are cell descriptors (nm/rho, unit/truth/P, …).
    ``make_job(cell, rep_index)`` returns a worker job dict.
    """
    jobs: List[Dict[str, Any]] = []
    for _ in range(max_rounds):
        round_jobs: List[Dict[str, Any]] = []
        for cell in cells:
            rep_parent = cell_rep_dir(cell)
            if not rep_parent.exists():
                n_valid, max_rep = 0, -1
            else:
                n_valid, max_rep = count_valid_in_dirs(sorted(rep_parent.glob("rep*")), valid_fn)
            need = target_r - n_valid
            if need <= 0:
                continue
            next_rep = max_rep + 1
            for i in range(need):
                round_jobs.append(make_job(cell, next_rep + i))
        if not round_jobs:
            break
        jobs.extend(round_jobs)
        # One round at a time; caller runs workers between rounds when using iteratively.
        break
    return jobs
