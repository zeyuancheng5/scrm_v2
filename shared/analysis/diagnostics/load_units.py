"""Load empirical Unit1 / Unit2 response matrices."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

from paths import EMP_DATA, ensure_repo_on_path

ensure_repo_on_path()

from estimators.scrm_r.data import load_empirical, slice_unit  # noqa: E402


def load_full(data_dir: Path | None = None):
    return load_empirical(Path(data_dir) if data_dir is not None else EMP_DATA)


def load_unit(unit: str, data_dir: Path | None = None) -> Tuple:
    """
    Returns P, N, m_design, n_design, state_design, response_index
    unit: Unit1 / Unit2 / short_14 / short_10
    """
    P0, _, m_all, n_all, sd_all, ri_all = load_full(data_dir)
    return slice_unit(P0, m_all, n_all, sd_all, ri_all, unit)


def load_both(data_dir: Path | None = None) -> Dict[str, Tuple]:
    return {
        "Unit1": load_unit("Unit1", data_dir),
        "Unit2": load_unit("Unit2", data_dir),
    }
