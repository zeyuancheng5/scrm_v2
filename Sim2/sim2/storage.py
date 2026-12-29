"""On-disk layout for one replication — deliberately few, deliberately small files.

Why this module exists
----------------------
The first version of this package wrote one ``.npy`` per item per model:

    param_true_0.npy … param_true_19.npy
    param_full_0.npy … param_full_19.npy
    params_SCRM_0.npy … params_SCRM_19.npy      (× 4 models)

That is 40 + 80 = 120 tiny files per replication, i.e. ~430 000 files for the full
3600-replication design.  Total bytes were never the problem (~0.7 GB); the *file
count* was: tar/rsync/scp spend most of their time on per-file metadata, and a
40 GB volume with a small inode budget should not be filled with 3-byte payloads.

Every item in a replication shares the same item structure (the design is
homogeneous), so all items have the same number of free parameters and the
per-item vectors stack into one ``(N, K)`` matrix.  That is what this module does:

    data stage                      fits stage (per model)
    -----------------------------   --------------------------------------
    response_index.npy   (P, N)     theta_<tag>.npy    (P, D)   D = 2 or 1
    gamma_true.npy       (P,)       params_<tag>.npy   (N, K)
    theta_true.npy       (P,)       fit_<tag>.json     scalars + metrics
    param_true.npy       (N, K)
    param_full.npy       (N, K)
    meta.json

6 files for the data + 3 files per fitted model.  With seven models (four Python
plus three R/`mirt`) that is 6 + 21 = 27 files per replication, ~97 000 for the
whole study — a 4.4× reduction in file count at the same byte volume, and no loss
of information: ``param_true.npy[i]`` is exactly the old ``param_true_<i>.npy``.

Everything is still plain ``.npy``: no archive format, no compression, so a partial
write can only ever leave one file bad, and any tool (numpy, R via reticulate,
MATLAB) can read the tree without this package.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

import protocol_sim2 as PR

# --------------------------------------------------------------------------- names
RESPONSE = "response_index.npy"
GAMMA = "gamma_true.npy"
THETA_TRUE = "theta_true.npy"
PARAM_TRUE = "param_true.npy"
PARAM_FULL = "param_full.npy"
META = "meta.json"

DATA_ARRAYS = (RESPONSE, GAMMA, THETA_TRUE, PARAM_TRUE, PARAM_FULL)
DATA_FILES = DATA_ARRAYS + (META,)


def theta_name(model_tag: str) -> str:
    return f"theta_{model_tag}.npy"


def params_name(model_tag: str) -> str:
    return f"params_{model_tag}.npy"


def fit_name(model_tag: str) -> str:
    return f"fit_{model_tag}.json"


# --------------------------------------------------------------------------- write
def _atomic_npy(path: Path, arr: np.ndarray) -> None:
    """``np.save`` to a temp name, then rename.

    A kill in the middle of a write therefore leaves either the old file or no
    file, never a half-written array that ``np.load`` would happily misread.
    """
    tmp = path.with_name(f".tmp_{path.name}")
    np.save(tmp, np.asarray(arr))
    tmp.replace(path)


def _stack_per_item(vectors: Sequence[np.ndarray], what: str) -> np.ndarray:
    rows = [np.asarray(v, dtype=np.float64).ravel() for v in vectors]
    if not rows:
        return np.zeros((0, 0), dtype=np.float64)
    k = {r.size for r in rows}
    if len(k) != 1:
        # Homogeneous designs guarantee this; a mixed design would need per-item
        # specs, and silently padding would corrupt the comparison with the truth.
        raise ValueError(
            f"{what}: items have different parameter counts {sorted(k)}; "
            "the stacked layout assumes a homogeneous item design"
        )
    return np.vstack(rows)


def save_data(
    rep_dir: Path,
    *,
    response_index: np.ndarray,
    gamma: np.ndarray,
    theta: np.ndarray,
    params: Sequence[np.ndarray],
    params_full: Sequence[np.ndarray],
) -> None:
    rep_dir = Path(rep_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    _atomic_npy(rep_dir / RESPONSE, np.asarray(response_index, dtype=np.int16))
    _atomic_npy(rep_dir / GAMMA, np.asarray(gamma, dtype=np.float64).ravel())
    _atomic_npy(rep_dir / THETA_TRUE, np.asarray(theta, dtype=np.float64).ravel())
    _atomic_npy(rep_dir / PARAM_TRUE, _stack_per_item(params, "param_true"))
    has_full = params_full is not None and len(params_full) > 0
    if has_full:
        _atomic_npy(rep_dir / PARAM_FULL, _stack_per_item(params_full, "param_full"))


def save_model(
    rep_dir: Path,
    model_tag: str,
    *,
    theta: np.ndarray,
    params: Sequence[np.ndarray] | np.ndarray | None = None,
) -> None:
    """Write one model's person scores and (optionally) its item parameters."""
    rep_dir = Path(rep_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    th = np.asarray(theta, dtype=np.float64)
    if th.ndim == 1:
        th = th[:, None]
    _atomic_npy(rep_dir / theta_name(model_tag), th)
    if params is not None:
        if isinstance(params, np.ndarray) and params.ndim == 2:
            mat = np.asarray(params, dtype=np.float64)
        else:
            mat = _stack_per_item(list(params), f"params[{model_tag}]")
        _atomic_npy(rep_dir / params_name(model_tag), mat)


# --------------------------------------------------------------------------- read
def load_data(rep_dir: Path) -> Dict[str, np.ndarray]:
    rep_dir = Path(rep_dir)
    out: Dict[str, np.ndarray] = {
        "response_index": np.load(rep_dir / RESPONSE),
        "gamma_true": np.load(rep_dir / GAMMA),
        "theta_true": np.load(rep_dir / THETA_TRUE),
        "param_true": np.load(rep_dir / PARAM_TRUE),
    }
    p = rep_dir / PARAM_FULL
    out["param_full"] = np.load(p) if p.is_file() else np.zeros((0, 0))
    return out


def load_theta(rep_dir: Path, model_tag: str) -> np.ndarray:
    return np.load(Path(rep_dir) / theta_name(model_tag))


def load_params(rep_dir: Path, model_tag: str) -> np.ndarray:
    return np.load(Path(rep_dir) / params_name(model_tag))


def load_item_params(rep_dir: Path, model_tag: str) -> List[np.ndarray]:
    """Per-item views of the stacked matrix, for code that loops over items."""
    mat = load_params(rep_dir, model_tag)
    return [np.ascontiguousarray(mat[i]) for i in range(mat.shape[0])]


def load_truth_item_params(rep_dir: Path, *, full: bool = False) -> List[np.ndarray]:
    name = PARAM_FULL if full else PARAM_TRUE
    p = Path(rep_dir) / name
    if not p.is_file():
        return []
    mat = np.load(p)
    return [np.ascontiguousarray(mat[i]) for i in range(mat.shape[0])]


def data_complete(rep_dir: Path) -> bool:
    rep_dir = Path(rep_dir)
    return all((rep_dir / f).is_file() for f in DATA_FILES)


def model_arrays_complete(rep_dir: Path, model_tag: str) -> bool:
    rep_dir = Path(rep_dir)
    return (rep_dir / theta_name(model_tag)).is_file()


# --------------------------------------------------------------------------- json
def read_json(path: Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001  (a truncated json is treated as "no record")
        return {}


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".tmp_{p.name}")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


# --------------------------------------------------------------------------- budget
def rep_footprint(rep_dir: Path) -> Dict[str, float]:
    """Bytes and file count of one finished replication (used by the budget tool)."""
    files = [p for p in Path(rep_dir).rglob("*") if p.is_file()]
    return {
        "files": float(len(files)),
        "bytes": float(sum(p.stat().st_size for p in files)),
    }


def protocol_ok(rec: Dict[str, Any], *, fit_stage: bool) -> bool:
    """Whether a record was written under the protocol this process is running."""
    want = PR.PROTOCOL_ID if fit_stage else PR.DATA_PROTOCOL_ID
    return rec.get("protocol") == want
