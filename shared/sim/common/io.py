"""Save/load per-repetition simulation bundles (raw data + fits)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def rep_path(base: Path, *parts: str) -> Path:
    p = Path(base).joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def meta_path(rep_dir: Path) -> Path:
    return Path(rep_dir) / "meta.json"


def is_rep_done(rep_dir: Path, *, require_ok: bool = True) -> bool:
    mp = meta_path(rep_dir)
    if not mp.exists():
        return False
    if not require_ok:
        return True
    try:
        meta = json.loads(mp.read_text(encoding="utf-8"))
        return bool(meta.get("ok", 0))
    except Exception:  # noqa: BLE001
        return False


def write_meta(rep_dir: Path, meta: Dict[str, Any]) -> None:
    rep_path(rep_dir)
    meta_path(rep_dir).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def read_meta(rep_dir: Path) -> Dict[str, Any]:
    return json.loads(meta_path(rep_dir).read_text(encoding="utf-8"))


def save_arrays(rep_dir: Path, **named_arrays: np.ndarray) -> None:
    rep_path(rep_dir)
    for name, arr in named_arrays.items():
        np.save(Path(rep_dir) / f"{name}.npy", np.asarray(arr))


def load_array(rep_dir: Path, name: str) -> np.ndarray:
    return np.load(Path(rep_dir) / f"{name}.npy")


def save_json(rep_dir: Path, name: str, obj: Any) -> None:
    (Path(rep_dir) / name).write_text(json.dumps(obj, indent=2), encoding="utf-8")


def load_json(rep_dir: Path, name: str) -> Any:
    return json.loads((Path(rep_dir) / name).read_text(encoding="utf-8"))


def save_response_bundle(
    rep_dir: Path,
    *,
    response_index: np.ndarray,
    gamma: Optional[np.ndarray] = None,
    theta: Optional[np.ndarray] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    save_arrays(rep_dir, response_index=response_index)
    if gamma is not None:
        save_arrays(rep_dir, gamma_true=gamma)
    if theta is not None:
        save_arrays(rep_dir, theta_true=theta)
    if meta is not None:
        write_meta(rep_dir, meta)


def save_fit_bundle(
    rep_dir: Path,
    fit: Dict[str, Any],
    *,
    prefix: str = "",
) -> None:
    """
    Persist full person EAPs + per-item β (same spirit as S1).

    prefix="" → gamma_hat.npy, theta_hat.npy, param_hat_{i}.npy
    prefix="SCRM_h" → gamma_hat_SCRM-h.npy, theta_hat_SCRM-h.npy, param_hat_SCRM-h_{i}.npy
    """
    rep_dir = Path(rep_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{prefix}" if prefix else ""
    if "gamma" in fit:
        save_arrays(rep_dir, **{f"gamma_hat{tag}": np.asarray(fit["gamma"], dtype=np.float64)})
    if "theta" in fit:
        save_arrays(rep_dir, **{f"theta_hat{tag}": np.asarray(fit["theta"], dtype=np.float64)})
    params = fit.get("params")
    if params is not None:
        for i, p in enumerate(params):
            save_arrays(rep_dir, **{f"param_hat{tag}_{i}": np.asarray(p, dtype=np.float64)})
