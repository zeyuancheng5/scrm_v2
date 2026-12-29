"""Small array/meta helpers (no project-level dependencies)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np


def save_arrays(rep_dir: Path, **named: np.ndarray) -> None:
    rep_dir = Path(rep_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    for name, arr in named.items():
        # atomic-ish write so an interrupted run never leaves a half file
        # (note: np.save appends ".npy" unless the path already ends with it)
        target = rep_dir / f"{name}.npy"
        tmp = rep_dir / f".tmp_{name}.npy"
        np.save(tmp, np.asarray(arr))
        tmp.replace(target)


def load_array(rep_dir: Path, name: str) -> np.ndarray:
    return np.load(Path(rep_dir) / f"{name}.npy")


def has_array(rep_dir: Path, name: str) -> bool:
    return (Path(rep_dir) / f"{name}.npy").is_file()


def meta_get(meta: Dict[str, Any], key: str, default=None):
    return meta.get(key, default)
