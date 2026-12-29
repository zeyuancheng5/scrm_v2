#!/usr/bin/env python
"""Fit SCRM-Linear (K=11->31, max_iter=500) and Fast Unrestricted 2D-NRM (K=31, max_iter=2000)
on Simulation 2 datasets (all 9 cells per n-m, N_rep=5 by default). Saves per-(n-m) CSVs incrementally."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(var, "1")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")

import numpy as np
import pandas as pd

BASE_DIR = Path(".")
RAW_S5 = BASE_DIR / "results" / "raw" / "S5" / "raw"
PKG_DIR = BASE_DIR / "new-results" / "scrm_pkg"
OUT_DIR = BASE_DIR / "new-results" / "Simulation_2_Channel_Strength" / "output"

sys.path.insert(0, str(PKG_DIR))


def feasible_states(m: int, n: int) -> List[Tuple[int, int]]:
    out = []
    for s in range(1, n + 1):
        h_min = max(0, s - (n - m))
        h_max = min(m, s)
        for h in range(h_min, h_max + 1):
            out.append((s, h))
    return out


def corr(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def residualize(y: np.ndarray, control: np.ndarray) -> np.ndarray:
    X = np.column_stack([np.ones_like(control), control])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def partial_corr(x: np.ndarray, y: np.ndarray, control: np.ndarray) -> float:
    return corr(residualize(x, control), residualize(y, control))


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def ortho_procrustes(X: np.ndarray, Target: np.ndarray) -> np.ndarray:
    Xs = (X - X.mean(0)) / np.maximum(X.std(0), 1e-12)
    Ts = (Target - Target.mean(0)) / np.maximum(Target.std(0), 1e-12)
    u, _, vt = np.linalg.svd(Xs.T @ Ts)
    return Xs @ (u @ vt)


def _worker_fit_one(job: Tuple[str, int, int, int, int]) -> List[Dict]:
    sys.path.insert(0, str(PKG_DIR))
    from estimators.scrm_r.fit_linear import fit_scrm_linear
    from estimators.scrm_r.fit_nrm2d_fast import fit_nrm2d_unrestricted_fast

    rep_dir_str, k_coarse, k_fine, k_nrm, max_iter_nrm = job
    rep_dir = Path(rep_dir_str)
    meta = json.loads((rep_dir / "meta.json").read_text(encoding="utf-8"))
    n = int(meta["n"])
    m = int(meta["m"])
    N = int(meta["N"])
    P = int(meta["P"])
    states = feasible_states(m, n)
    states_arr = np.asarray(states, dtype=np.int64)

    resp = np.load(rep_dir / "response_index.npy")
    phi_true = np.load(rep_dir / "gamma_true.npy")
    theta_true = np.load(rep_dir / "theta_true.npy")
    selected = states_arr[resp]
    sbar = selected[:, :, 0].mean(axis=1)
    rbar = (2 * selected[:, :, 1] - selected[:, :, 0]).mean(axis=1)
    obs_target = np.column_stack([sbar, rbar])

    m_design = [m] * N
    n_design = [n] * N
    state_design = [states] * N

    base = {
        "nm": str(meta["nm"]),
        "delta_s": float(meta["kappa_s"]),
        "delta_r": float(meta["kappa_r"]),
        "rep": int(meta["rep"]),
        "rep_dir": str(rep_dir),
    }

    rows = []

    # 1) SCRM-Linear (coarse-to-fine K=11->31, max_iter_fine=500, free rho)
    t0 = time.perf_counter()
    pack_lin = fit_scrm_linear(
        P, N, m_design, n_design, state_design, resp,
        est_cov=True, coarse_to_fine=True, K_coarse=k_coarse, K_fine=k_fine, verbose=False,
    )
    t_lin = time.perf_counter() - t0
    mf_lin = pack_lin["modelfit"]
    phi_lin = np.asarray(pack_lin["theta_s"], dtype=np.float64)
    theta_lin = np.asarray(pack_lin["theta_h"], dtype=np.float64)
    rows.append({
        **base,
        "model": "SCRM-Linear",
        "converged": bool(mf_lin["converged"]),
        "n_iter": int(pack_lin["technical"]["itertime"]),
        "neg2LL": float(mf_lin["-2LL"]),
        "AIC": float(mf_lin["AIC"]),
        "BIC": float(mf_lin["BIC"]),
        "CAIC": float(mf_lin["CAIC"]),
        "q": int(mf_lin["param_count"]),
        "cov_est": float(pack_lin["cov_est"]),
        "rmse_phi": rmse(phi_lin, phi_true),
        "rmse_theta": rmse(theta_lin, theta_true),
        "phi_phi_true": corr(phi_lin, phi_true),
        "phi_theta_true": corr(phi_lin, theta_true),
        "theta_theta_true": corr(theta_lin, theta_true),
        "theta_phi_true": corr(theta_lin, phi_true),
        "phi_s_partial": partial_corr(phi_lin, sbar, theta_lin),
        "theta_r_partial": partial_corr(theta_lin, rbar, phi_lin),
        "phi_r_partial": partial_corr(phi_lin, rbar, theta_lin),
        "theta_s_partial": partial_corr(theta_lin, sbar, phi_lin),
        "runtime_sec": round(t_lin, 3),
    })

    # 2) Fast Unrestricted 2D-NRM (K=31, max_iter=2000, orthogonal N(0, I_2))
    t1 = time.perf_counter()
    pack_nrm = fit_nrm2d_unrestricted_fast(
        P, N, m_design, n_design, state_design, resp,
        K_fine=k_nrm, max_iter_single=max_iter_nrm,
    )
    t_nrm = time.perf_counter() - t1
    mf_nrm = pack_nrm["modelfit"]
    raw_mat = np.column_stack([pack_nrm["theta_s"], pack_nrm["theta_h"]])

    for m_label, mat in [("2D-NRM (unrestricted)", raw_mat)]:
        d1, d2 = mat[:, 0], mat[:, 1]
        rows.append({
            **base,
            "model": m_label,
            "converged": bool(mf_nrm["converged"]),
            "n_iter": int(pack_nrm["technical"]["itertime"]),
            "neg2LL": float(mf_nrm["-2LL"]),
            "AIC": float(mf_nrm["AIC"]),
            "BIC": float(mf_nrm["BIC"]),
            "CAIC": float(mf_nrm["CAIC"]),
            "q": int(mf_nrm["param_count"]),
            "cov_est": 0.0,
            "rmse_phi": rmse(d1, phi_true),
            "rmse_theta": rmse(d2, theta_true),
            "phi_phi_true": corr(d1, phi_true),
            "phi_theta_true": corr(d1, theta_true),
            "theta_theta_true": corr(d2, theta_true),
            "theta_phi_true": corr(d2, phi_true),
            "phi_s_partial": partial_corr(d1, sbar, d2),
            "theta_r_partial": partial_corr(d2, rbar, d1),
            "phi_r_partial": partial_corr(d1, rbar, d2),
            "theta_s_partial": partial_corr(d2, sbar, d1),
            "runtime_sec": round(t_nrm, 3),
        })

    return rows


def render_progress(done: int, total: int, t_start: float) -> str:
    elapsed = time.perf_counter() - t_start
    rate = done / max(elapsed, 1e-6)
    eta = (total - done) / max(rate, 1e-6)
    width = 28
    filled = int(width * done / max(total, 1))
    bar = "#" * filled + "-" * (width - filled)
    return f"[{bar}] {done}/{total} ({100.0 * done / total:5.1f}%) | elapsed={elapsed:6.1f}s | ETA={eta:6.1f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nm-list", nargs="*", default=["4-2", "4-3", "5-3", "6-2"])
    ap.add_argument("--max-reps", type=int, default=5)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--k-coarse", type=int, default=11)
    ap.add_argument("--k-fine", type=int, default=31)
    ap.add_argument("--k-nrm", type=int, default=31)
    ap.add_argument("--max-iter-nrm", type=int, default=2000)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for nm in args.nm_list:
        out_path = OUT_DIR / f"sim2_py_{nm}_9cells_reps{args.max_reps}.csv"
        if out_path.exists() and not args.overwrite:
            print(f"[SKIP] {out_path.name} already exists.")
            continue

        rep_dirs: List[Path] = []
        nm_dir = RAW_S5 / nm
        for meta_path in sorted(nm_dir.glob("**/meta.json")):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not meta.get("ok"):
                continue
            if int(meta["rep"]) >= args.max_reps:
                continue
            rep_dirs.append(meta_path.parent)

        total = len(rep_dirs)
        print(f"\n=== [{nm}] datasets={total} (9 cells x {args.max_reps} reps) | workers={args.workers} | K_lin={args.k_coarse}->{args.k_fine}, K_nrm={args.k_nrm} (max_iter={args.max_iter_nrm}) ===", flush=True)
        if total == 0:
            continue

        jobs = [(str(p), args.k_coarse, args.k_fine, args.k_nrm, args.max_iter_nrm) for p in rep_dirs]
        rows: List[Dict] = []
        t0 = time.perf_counter()
        done = 0
        step_print = max(1, total // 15)

        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_worker_fit_one, j) for j in jobs]
            for fut in as_completed(futs):
                rows.extend(fut.result())
                done += 1
                if done == 1 or done == total or (done % step_print == 0):
                    print(" ", render_progress(done, total, t0), flush=True)

        df = pd.DataFrame(rows)
        df.to_csv(out_path, index=False)
        print(f"[SAVED] {nm}: {len(df)} rows -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
