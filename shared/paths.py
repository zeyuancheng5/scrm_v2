"""Project root = this folder (self-contained; no sibling-repo dependency)."""
from __future__ import annotations

import blas_guard  # noqa: F401  # pin BLAS before numpy anywhere below

import sys
from pathlib import Path

# scrm_linked/ is the deployable project root
ROOT = Path(__file__).resolve().parent

OUT_DIR = ROOT / "output"
OUT_EMP = OUT_DIR / "emp"
OUT_SIM = OUT_DIR / "sim"
OUT_SMOKE = OUT_DIR / "smoke"
OUT_PLOT = OUT_DIR / "plot"
R_SCRIPT = ROOT / "r" / "fit_mirt_once.R"
EMP_DATA = ROOT.parent / "Empirical_Analysis" / "data"


def ensure_repo_on_path() -> Path:
    """Put project root on sys.path so `estimators`, `protocol`, `sim`, … import cleanly."""
    root = str(ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    return ROOT


def ensure_out_dirs() -> None:
    for d in (OUT_DIR, OUT_EMP, OUT_SIM, OUT_SMOKE, OUT_PLOT):
        d.mkdir(parents=True, exist_ok=True)


def unit_out_dir(tag: str, base: Path | None = None) -> Path:
    ensure_out_dirs()
    d = (base or OUT_EMP) / tag
    d.mkdir(parents=True, exist_ok=True)
    return d
