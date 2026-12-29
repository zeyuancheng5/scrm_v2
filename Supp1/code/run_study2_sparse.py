"""
Study 2 — sparse-layer recovery + empty-rate census.

Phase 1 (serial): rejection sampling → save sim bundles per layer/rep.
Phase 2 (parallel): SCRM-r recovery fit per saved rep (--workers).

Census:  python -m scripts.probe_s2_empty_rate
Recovery: python -m sim.run_study2_sparse --workers 32

Raw: output/sim/S2/raw/{nm}/layer{L}/rep{rep:04d}/
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from config import (
    S2_LAYER_QUOTA,
    S2_MAX_GEN_PER_CELL,
    S2_RECOVERY_N,
    S2_RECOVERY_P,
    S2_SPARSE_NM,
    homogeneous_design,
)
from paths import OUT_SIM, ensure_out_dirs, ensure_repo_on_path
from final_protocol import PROTOCOL_ID

ensure_repo_on_path()

import pandas as pd  # noqa: E402

from sim.common.fit_convergence import meta_has_recovery_fit_record
from sim.common.io import (  # noqa: E402
    is_rep_done,
    load_array,
    rep_path,
    save_arrays,
    save_response_bundle,
    write_meta,
)
from sim.common.parallel import bind_blas_single_thread, run_parallel, worker_count  # noqa: E402
from sim.common.progress import ProgressReporter, print_grouped_summary, s2_cell_key  # noqa: E402
from sim.common.recovery_fit import fit_scrm_r_recovery, save_recovery_fit_artifacts  # noqa: E402
from sim.dgp import simulate_scrm_r  # noqa: E402  # SCRM_r DGP (direct A/R)
from sim.sparse import rare_item_fraction  # noqa: E402

OUT = OUT_SIM / "S2"
RAW = OUT / "raw"
LAYERS = ("L0", "L1", "L2", "L3")


def _seed(n: int, m: int, attempt: int) -> int:
    return 2_000_000 + n * 100_000 + m * 10_000 + attempt


def _quota_from_disk(n: int, m: int, *, raw_root: Path) -> Dict[str, int]:
    """Count generated reps (response_index.npy present) per layer."""
    counts = {L: 0 for L in LAYERS}
    base = raw_root / f"{n}-{m}"
    if not base.exists():
        return counts
    for ly in LAYERS:
        layer_dir = base / f"layer{ly}"
        if not layer_dir.is_dir():
            continue
        for rd in layer_dir.glob("rep*"):
            if (rd / "response_index.npy").is_file():
                counts[ly] += 1
    return counts


def _cell_done(counts: Dict[str, int], quota: int) -> bool:
    return all(counts[L] >= quota for L in LAYERS)


def generate_cell(
    n: int,
    m: int,
    *,
    raw_root: Path,
    N: int,
    P: int,
    quota: int,
    max_gen: int,
) -> Dict[str, int]:
    """Serial rejection sampling: save sim data only (no fit)."""
    m_design, n_design, state_design = homogeneous_design(N, m, n)
    counts = _quota_from_disk(n, m, raw_root=raw_root)
    attempt = 0
    nm = f"{n}-{m}"
    print(f"[S2 gen] {nm} quota={counts} target={quota}/layer", flush=True)

    while not _cell_done(counts, quota) and attempt < max_gen:
        attempt += 1
        seed = _seed(n, m, attempt)
        try:
            sim = simulate_scrm_r(P, m_design, n_design, state_design, rho=0.0, seed=seed)
            sp = rare_item_fraction(sim["response_index"], state_design)
            layer = sp["layer"]
            if counts[layer] >= quota:
                continue
            rep_idx = counts[layer]
            rd = rep_path(raw_root, nm, f"layer{layer}", f"rep{rep_idx:04d}")
            if (rd / "response_index.npy").is_file():
                counts[layer] += 1
                continue

            save_response_bundle(
                rd,
                response_index=sim["response_index"],
                gamma=sim["gamma"],
                theta=sim["theta"],
            )
            for i, p in enumerate(sim["params"]):
                save_arrays(rd, **{f"param_true_{i}": p})
            write_meta(
                rd,
                {
                    "study": "S2",
                    "dgp": sim.get("dgp", "SCRM-r"),
                    "nm": nm,
                    "n": n,
                    "m": m,
                    "N": N,
                    "P": P,
                    "layer": layer,
                    "rep": rep_idx,
                    "attempt": attempt,
                    "seed": seed,
                    "ok": 0,
                    "stage": "generated",
                    "empty_rate": sp["empty_rate"],
                    "q_item": sp["q_item"],
                },
            )
            counts[layer] += 1
            if sum(counts.values()) % 20 == 0 or _cell_done(counts, quota):
                print(f"  [S2 gen {nm}] attempt={attempt} quota={counts}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  [S2 gen {nm}] attempt={attempt} ERROR: {exc}", flush=True)

    status = "complete" if _cell_done(counts, quota) else "partial"
    print(f"[S2 gen] {nm} {status} final_quota={counts}", flush=True)
    return counts


def _fit_job_list(
    cells: List[tuple[int, int]], *, raw_root: Path, resume: bool
) -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    for n, m in cells:
        base = raw_root / f"{n}-{m}"
        if not base.is_dir():
            continue
        for layer in LAYERS:
            layer_dir = base / f"layer{layer}"
            if not layer_dir.is_dir():
                continue
            for rd in sorted(layer_dir.glob("rep*")):
                if not (rd / "response_index.npy").is_file():
                    continue
                if resume and is_rep_done(rd):
                    try:
                        meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
                        if meta_has_recovery_fit_record(meta, rd):
                            continue
                    except Exception:  # noqa: BLE001
                        pass
                jobs.append(
                    {
                        "rep_dir": str(rd),
                        "n": n,
                        "m": m,
                        "layer": layer,
                        "force_rerun": not resume,
                    }
                )
    return jobs


def _s2_fit_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    ensure_repo_on_path()
    bind_blas_single_thread(force=True)
    rd = Path(job["rep_dir"])
    if is_rep_done(rd) and not job.get("force_rerun"):
        meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
        if meta_has_recovery_fit_record(meta, rd):
            return meta

    gen = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
    n, m = int(gen["n"]), int(gen["m"])
    N, P = int(gen["N"]), int(gen["P"])
    m_design, n_design, state_design = homogeneous_design(N, m, n)
    t0 = time.perf_counter()
    try:
        ri = load_array(rd, "response_index")
        gamma = load_array(rd, "gamma_true")
        theta = load_array(rd, "theta_true")
        true_params = [load_array(rd, f"param_true_{i}") for i in range(N)]

        fit_light, row = fit_scrm_r_recovery(
            P,
            N,
            m_design,
            n_design,
            state_design,
            ri,
            gamma,
            theta,
            true_params,
        )
        save_arrays(rd, gamma_hat=fit_light["gamma"], theta_hat=fit_light["theta"])
        for i, p in enumerate(fit_light["params"]):
            save_arrays(rd, **{f"param_hat_{i}": p})
        save_recovery_fit_artifacts(rd, fit_light, row, n_items=N)

        meta = {
            **gen,
            "estimation_protocol": PROTOCOL_ID,
            "rep_complete": 1,
            "ok": 1,
            "stage": "fitted",
            "sec": time.perf_counter() - t0,
            **row,
        }
        write_meta(rd, meta)
        return meta
    except Exception as exc:  # noqa: BLE001
        meta = {
            **gen,
            "rep_complete": 0,
            "ok": 0,
            "stage": "fit_failed",
            "error": str(exc)[:500],
            "sec": time.perf_counter() - t0,
        }
        write_meta(rd, meta)
        return meta


def collect_summary(raw_root: Path = RAW) -> pd.DataFrame:
    rows = []
    for mp in sorted(raw_root.glob("*/*/rep*/meta.json")):
        rows.append(json.loads(mp.read_text(encoding="utf-8")))
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="S2 sparse-layer recovery")
    ap.add_argument("--workers", type=int, default=1, help="fit workers (BLAS pinned to 1 thread each)")
    ap.add_argument("--per-layer", type=int, default=S2_LAYER_QUOTA)
    ap.add_argument("--max-gen", type=int, default=S2_MAX_GEN_PER_CELL)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", action="store_false", dest="resume")
    ap.add_argument("--generate-only", action="store_true")
    ap.add_argument("--fit-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    ensure_out_dirs()
    out = Path(args.out)
    raw_root = out / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)

    cells = list(S2_SPARSE_NM)
    if args.smoke:
        cells = cells[:1]
    quota = 2 if args.smoke else args.per_layer
    max_gen = 200 if args.smoke else args.max_gen

    t0 = time.perf_counter()

    if not args.fit_only:
        for n, m in cells:
            generate_cell(
                n,
                m,
                raw_root=raw_root,
                N=S2_RECOVERY_N,
                P=S2_RECOVERY_P,
                quota=quota,
                max_gen=max_gen,
            )

    if not args.generate_only:
        jobs = _fit_job_list(cells, raw_root=raw_root, resume=args.resume)
        nw = worker_count(args.workers, default=1)
        print(f"[S2 fit] jobs={len(jobs)} workers={nw}", flush=True)
        progress = ProgressReporter(
            "S2",
            len(jobs),
            log_path=out / "progress.log",
            cell_keys=s2_cell_key,
            cell_size=quota,
        )
        if jobs:
            if nw <= 1:
                for j in jobs:
                    progress.note(_s2_fit_worker(j))
            else:
                run_parallel(jobs, _s2_fit_worker, max_workers=nw, desc="S2", on_result=progress.note)
            progress.finish()
            df_fit = collect_summary(out / "raw")
            ok_df = df_fit[df_fit.ok == 1] if len(df_fit) and "ok" in df_fit.columns else df_fit
            print_grouped_summary("S2", ok_df, ["nm", "layer"], ["b_rmse", "r_g", "r_t", "empty_rate"])
            if len(ok_df) and "converged" in ok_df.columns:
                print(
                    f"[S2] fit converged={ok_df.converged.astype(int).sum()}/{len(ok_df)} "
                    f"({100.0 * ok_df.converged.astype(int).mean():.1f}%)",
                    flush=True,
                )

    df = collect_summary(out / "raw")
    meta = {
        "per_layer": quota,
        "cells": [f"{n}-{m}" for n, m in cells],
        "elapsed_sec": time.perf_counter() - t0,
        "n_ok": int((df["ok"] == 1).sum()) if len(df) else 0,
        "n_total": int(len(df)),
    }
    df.to_csv(out / "recovery_by_layer.csv", index=False)
    (out / "recovery_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[S2] → {out/'recovery_by_layer.csv'} ({meta['n_ok']} ok)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
