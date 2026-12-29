"""
Unified protocol: one dataset → same tables for sim cells and emp units.

Usage:
    from analysis.protocol.pipeline import run_protocol
    out = run_protocol(ri, m_design, n_design, state_design, tag="Unit1", out_dir=...)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config import DEFAULT_MODELS, MIRT_WORKDIR_NAME
from paths import ensure_out_dirs, ensure_repo_on_path
from analysis.protocol.disentangle import disentangle_table
from analysis.protocol.fit_suite import fit_named, ic_table
from analysis.protocol.item_params import scrm_r_item_params_table
from analysis.fisher.info_se import info_se_table, l_series_info_compare
from analysis.protocol.role import role_table
from analysis.protocol.sparse import sparse_table
from analysis.protocol.split_a import split_a_table

ensure_repo_on_path()


def _modal_mn(m_design: Sequence[int], n_design: Sequence[int]) -> Tuple[int, int]:
    """For GPCM scoring when items are homogeneous; else use first item."""
    return int(m_design[0]), int(n_design[0])


def run_protocol(
    response_index: np.ndarray,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence,
    *,
    tag: str = "cell",
    out_dir: Optional[Path] = None,
    models: Sequence[str] = DEFAULT_MODELS,
    true_gamma: Optional[np.ndarray] = None,
    true_theta: Optional[np.ndarray] = None,
    use_true_gamma_split: bool = False,
    verbose: bool = False,
    compute_psd: bool = True,
    skip_mirt: bool = False,
) -> Dict:
    """
    Fit selected models and write protocol CSVs.

    Returns dict with DataFrames and paths; also writes to out_dir if given.
    """
    ensure_repo_on_path()
    ri = np.asarray(response_index, dtype=np.int64)
    P, N = ri.shape
    m0, n0 = _modal_mn(m_design, n_design)

    if skip_mirt:
        models = [m for m in models if m not in ("NRM", "GPCM_TF", "GPCM_PM", "GPCM_DI")]

    work_dir = None
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        work_dir = out_dir / MIRT_WORKDIR_NAME
        work_dir.mkdir(parents=True, exist_ok=True)

    fits: Dict[str, Dict] = {}
    errors = []
    t_all = time.perf_counter()
    for name in models:
        t0 = time.perf_counter()
        try:
            if verbose:
                print(f"[{tag}] fit {name} ...", flush=True)
            fits[name] = fit_named(
                name,
                P=P,
                N=N,
                m_design=list(m_design),
                n_design=list(n_design),
                state_design=list(state_design),
                response_index=ri,
                m=m0,
                n=n0,
                work_dir=work_dir,
                verbose=verbose,
            )
            if verbose:
                print(f"[{tag}] {name} done in {time.perf_counter()-t0:.1f}s", flush=True)
        except Exception as exc:  # noqa: BLE001
            errors.append({"model": name, "error": str(exc)})
            if verbose:
                print(f"[{tag}] {name} FAILED: {exc}", flush=True)

    fit_ic = ic_table(fits, P, tag=tag)
    role = role_table(
        fits, ri, state_design, tag=tag, true_gamma=true_gamma, true_theta=true_theta
    )
    split_a = split_a_table(
        fits, tag=tag, true_gamma=true_gamma, use_true_gamma=use_true_gamma_split
    )
    disent = disentangle_table(
        fits, tag=tag, true_gamma=true_gamma, true_theta=true_theta
    )
    info = info_se_table(fits, response_index=ri, tag=tag, compute_psd=compute_psd)
    l_series = pd.DataFrame()
    if "SCRM-r" in fits and "SCRM-h" in fits:
        l_series = l_series_info_compare(fits, ri, state_design, tag=tag)
    sparse = sparse_table(ri, state_design, tag=tag)

    meta = {
        "tag": tag,
        "P": P,
        "N": N,
        "m0": m0,
        "n0": n0,
        "models_requested": list(models),
        "models_ok": list(fits.keys()),
        "errors": errors,
        "runtime_sec": float(time.perf_counter() - t_all),
        "has_true_latents": true_gamma is not None,
    }

    result = {
        "fits": fits,
        "fit_ic": fit_ic,
        "role": role,
        "split_a": split_a,
        "disentangle": disent,
        "info_se": info,
        "l_series_info_compare": l_series,
        "sparse": sparse,
        "meta": meta,
        "out_dir": out_dir,
    }

    if out_dir is not None:
        ensure_out_dirs()
        fit_ic.to_csv(out_dir / "fit_ic.csv", index=False)
        role.to_csv(out_dir / "role.csv", index=False)
        split_a.to_csv(out_dir / "split_a.csv", index=False)
        disent.to_csv(out_dir / "disentangle.csv", index=False)
        info.to_csv(out_dir / "info_se.csv", index=False)
        if len(l_series):
            l_series.to_csv(out_dir / "l_series_info_compare.csv", index=False)
        sparse.to_csv(out_dir / "sparse.csv", index=False)
        if "SCRM-r" in fits:
            scrm_r_item_params_table(
                fits["SCRM-r"], m_design, n_design, tag=tag
            ).to_csv(out_dir / "scrm_r_item_params.csv", index=False)
        with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        if errors:
            pd.DataFrame(errors).to_csv(out_dir / "errors.csv", index=False)

    return result
