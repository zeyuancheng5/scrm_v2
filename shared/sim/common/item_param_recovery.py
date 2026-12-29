"""Pooled item-parameter recovery metrics (all items × scalar elements per rep)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np

from sim.metrics import corr


def pooled_block_metrics(true: np.ndarray, est: np.ndarray) -> Dict[str, float]:
    """Summary of one parameter block across all items in a rep."""
    t = np.asarray(true, dtype=np.float64).ravel()
    e = np.asarray(est, dtype=np.float64).ravel()
    d = e - t
    n = int(t.size)
    if n == 0:
        return {
            "n": 0.0,
            "true_mean": float("nan"),
            "hat_mean": float("nan"),
            "true_sd": float("nan"),
            "hat_sd": float("nan"),
            "bias": float("nan"),
            "mae": float("nan"),
            "rmse": float("nan"),
            "r": float("nan"),
        }
    return {
        "n": float(n),
        "true_mean": float(np.mean(t)),
        "hat_mean": float(np.mean(e)),
        "true_sd": float(np.std(t)),
        "hat_sd": float(np.std(e)),
        "bias": float(np.mean(d)),
        "mae": float(np.mean(np.abs(d))),
        "rmse": float(np.sqrt(np.mean(d**2))),
        "r": corr(t, e),
    }


def metrics_from_chunks(chunks: Mapping[str, Iterable[Tuple[np.ndarray, np.ndarray]]]) -> Dict[str, float]:
    """Flatten per-item slices into pooled metrics per block name (A/R/b or A/C/b)."""
    out: Dict[str, float] = {}
    for name, pairs in chunks.items():
        t_all = np.concatenate([np.asarray(p[0], dtype=np.float64).ravel() for p in pairs])
        e_all = np.concatenate([np.asarray(p[1], dtype=np.float64).ravel() for p in pairs])
        block = pooled_block_metrics(t_all, e_all)
        for key, val in block.items():
            out[f"{name}_{key}"] = val
        # Back-compat aliases used in legacy meta/recovery.csv
        out[f"{name}_bias"] = block["bias"]
        out[f"{name}_rmse"] = block["rmse"]
        out[f"{name}_r"] = block["r"]
    return out


def loading_metrics_scrm_r_ar(
    true_params: Sequence[np.ndarray],
    est_params: Sequence[np.ndarray],
    specs: Sequence,
) -> Dict[str, float]:
    chunks: Dict[str, list] = {"A": [], "R": [], "b": []}
    for tp, ep, sp in zip(true_params, est_params, specs):
        chunks["b"].append((tp[sp.b_slice], ep[sp.b_slice]))
        chunks["A"].append((tp[sp.A_slice], ep[sp.A_slice]))
        chunks["R"].append((tp[sp.R_slice], ep[sp.R_slice]))
    return metrics_from_chunks(chunks)


def loading_metrics_scrm_h_ar(
    true_params: Sequence[np.ndarray],
    est_params: Sequence[np.ndarray],
    specs: Sequence,
) -> Dict[str, float]:
    chunks: Dict[str, list] = {"A": [], "C": [], "b": []}
    for tp, ep, sp in zip(true_params, est_params, specs):
        chunks["b"].append((tp[sp.b_slice], ep[sp.b_slice]))
        chunks["A"].append((tp[sp.A_slice], ep[sp.A_slice]))
        chunks["C"].append((tp[sp.C_slice], ep[sp.C_slice]))
    return metrics_from_chunks(chunks)


def _load_param_arrays(rep_dir: Path, n_items: int) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
    true_params: list[np.ndarray] = []
    est_params: list[np.ndarray] = []
    for i in range(n_items):
        tp = rep_dir / f"param_true_{i}.npy"
        ep = rep_dir / f"param_hat_{i}.npy"
        if not tp.exists() or not ep.exists():
            return None
        true_params.append(np.load(tp))
        est_params.append(np.load(ep))
    return true_params, est_params


def item_metrics_from_rep_dir(rep_dir: Path, meta: Mapping | None = None) -> Dict[str, float]:
    """Recompute pooled item metrics from saved .npy (no refit)."""
    rep_dir = Path(rep_dir)
    meta_path = rep_dir / "meta.json"
    if meta is None:
        if not meta_path.exists():
            return {}
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    from config import homogeneous_design

    n, m, N = int(meta["n"]), int(meta["m"]), int(meta["N"])
    m_design, n_design, state_design = homogeneous_design(N, m, n)
    fit = str(meta.get("fit", meta.get("dgp", "SCRM-r")))

    true_est = _load_param_arrays(rep_dir, len(m_design))
    if true_est is None:
        return {}
    true_params, est_params = true_est

    if "SCRM-h" in fit:
        from estimators.scrm_h.models_ar import make_scrm_h_specs

        specs = make_scrm_h_specs(m_design, n_design, state_design)
        return loading_metrics_scrm_h_ar(true_params, est_params, specs)

    from estimators.scrm_r.models_ar import make_scrm_r_specs

    specs = make_scrm_r_specs(m_design, n_design, state_design)
    return loading_metrics_scrm_r_ar(true_params, est_params, specs)


ITEM_PARAM_COLS_SCRM_R = [
    "A_n",
    "A_true_mean",
    "A_hat_mean",
    "A_true_sd",
    "A_hat_sd",
    "A_bias",
    "A_mae",
    "A_rmse",
    "A_r",
    "R_n",
    "R_true_mean",
    "R_hat_mean",
    "R_true_sd",
    "R_hat_sd",
    "R_bias",
    "R_mae",
    "R_rmse",
    "R_r",
    "b_n",
    "b_true_mean",
    "b_hat_mean",
    "b_true_sd",
    "b_hat_sd",
    "b_bias",
    "b_mae",
    "b_rmse",
    "b_r",
]

ITEM_PARAM_COLS_SCRM_H = [
    "A_n",
    "A_true_mean",
    "A_hat_mean",
    "A_true_sd",
    "A_hat_sd",
    "A_bias",
    "A_mae",
    "A_rmse",
    "A_r",
    "C_n",
    "C_true_mean",
    "C_hat_mean",
    "C_true_sd",
    "C_hat_sd",
    "C_bias",
    "C_mae",
    "C_rmse",
    "C_r",
    "b_n",
    "b_true_mean",
    "b_hat_mean",
    "b_true_sd",
    "b_hat_sd",
    "b_bias",
    "b_mae",
    "b_rmse",
    "b_r",
]

ITEM_PARAM_ID_COLS = [
    "study",
    "dgp",
    "fit",
    "nm",
    "n",
    "m",
    "N",
    "P",
    "rep",
    "seed",
    "ok",
]


def item_param_row(meta: Mapping, metrics: Mapping[str, float], *, fit: str | None = None) -> Dict[str, float]:
    """One rep row for item_params_by_rep.csv."""
    fit_name = fit or str(meta.get("fit", meta.get("dgp", "SCRM-r")))
    param_cols = ITEM_PARAM_COLS_SCRM_H if "SCRM-h" in fit_name else ITEM_PARAM_COLS_SCRM_R
    row = {k: meta.get(k) for k in ITEM_PARAM_ID_COLS if k in meta}
    for col in param_cols:
        if col in metrics:
            row[col] = metrics[col]
    return row
