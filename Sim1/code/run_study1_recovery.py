"""
Study 1 — dense recovery (8 nm, L0-only filter).

Raw per rep: output/sim/S1/raw/{nm}/N{N}_P{P}/rep{rep:04d}/
Summary:      output/sim/S1/recovery.csv  (from analyze or inline)

  python -m sim.run_study1_recovery --workers 8
  python -m sim.run_study1_recovery --smoke
  python -m sim.analyze.s1_summary
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from config import (
    NM_GRID,
    S1_EMPTY_MAX,
    S1_MAX_GEN_PER_REP,
    S1_N_LIST,
    S1_P_LIST,
    S1_R_PER_CELL,
    homogeneous_design,
)
from paths import OUT_SIM, ensure_out_dirs, ensure_repo_on_path
from final_protocol import PROTOCOL_ID

ensure_repo_on_path()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sim.common.fit_convergence import meta_has_recovery_fit_record
from sim.common.io import is_rep_done, rep_path, save_arrays, save_response_bundle, write_meta  # noqa: E402
from sim.common.parallel import bind_blas_single_thread, run_parallel, worker_count  # noqa: E402
from sim.common.progress import ProgressReporter, print_grouped_summary, s1_cell_key  # noqa: E402
from sim.common.recovery_fit import fit_scrm_r_recovery, save_recovery_fit_artifacts  # noqa: E402
from sim.dgp import simulate_scrm_r  # noqa: E402  # SCRM_r DGP (direct A/R)
from sim.sparse import rare_item_fraction  # noqa: E402

OUT = OUT_SIM / "S1"
RAW = OUT / "raw"


def _seed(n: int, m: int, N: int, P: int, rep: int, attempt: int) -> int:
    return 10_000 + n * 100_000 + m * 10_000 + N * 1_000 + P * 10 + rep * 100 + attempt


def _job_list(
    *,
    raw_root: Path,
    r_per_cell: int,
    n_list: tuple[int, ...],
    p_list: tuple[int, ...],
    resume: bool,
) -> List[Dict[str, Any]]:
    jobs = []
    for n, m in NM_GRID:
        for N in n_list:
            for P in p_list:
                for rep in range(r_per_cell):
                    rd = rep_path(raw_root, f"{n}-{m}", f"N{N}_P{P}", f"rep{rep:04d}")
                    if resume and is_rep_done(rd):
                        try:
                            meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
                            if meta_has_recovery_fit_record(meta, rd):
                                continue
                        except Exception:  # noqa: BLE001
                            pass
                    jobs.append(
                        {
                            "n": n,
                            "m": m,
                            "N": N,
                            "P": P,
                            "rep": rep,
                            "rep_dir": str(rd),
                            "force_rerun": not resume,
                        }
                    )
    return jobs


def _s1_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    ensure_repo_on_path()
    bind_blas_single_thread(force=True)
    n, m, N, P, rep = job["n"], job["m"], job["N"], job["P"], job["rep"]
    rd = Path(job["rep_dir"])
    if is_rep_done(rd) and not job.get("force_rerun"):
        meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
        if meta_has_recovery_fit_record(meta, rd):
            return {"ok": 1, "skipped": 1, **{k: meta[k] for k in meta if k != "params"}}

    m_design, n_design, state_design = homogeneous_design(N, m, n)
    t0 = time.perf_counter()
    try:
        sim = None
        sp = None
        for attempt in range(S1_MAX_GEN_PER_REP):
            seed = _seed(n, m, N, P, rep, attempt)
            sim = simulate_scrm_r(P, m_design, n_design, state_design, rho=0.0, seed=seed)
            sp = rare_item_fraction(sim["response_index"], state_design)
            if sp["empty_rate"] <= S1_EMPTY_MAX:
                break
        else:
            raise RuntimeError(f"L0 not reached in {S1_MAX_GEN_PER_REP} attempts")

        fit_light, row = fit_scrm_r_recovery(
            P,
            N,
            m_design,
            n_design,
            state_design,
            sim["response_index"],
            sim["gamma"],
            sim["theta"],
            sim["params"],
        )
        save_response_bundle(
            rd,
            response_index=sim["response_index"],
            gamma=sim["gamma"],
            theta=sim["theta"],
            meta={},
        )
        save_arrays(rd, gamma_hat=fit_light["gamma"], theta_hat=fit_light["theta"])
        for i, p in enumerate(sim["params"]):
            save_arrays(rd, **{f"param_true_{i}": p})
            save_arrays(rd, **{f"param_hat_{i}": fit_light["params"][i]})
        save_recovery_fit_artifacts(rd, fit_light, row, n_items=N)
        meta = {
            "study": "S1",
            "estimation_protocol": PROTOCOL_ID,
            "dgp": sim.get("dgp", "SCRM-r"),
            "fit": "SCRM-r",
            "nm": f"{n}-{m}",
            "n": n,
            "m": m,
            "N": N,
            "P": P,
            "rep": rep,
            "seed": seed,
            "n_gen_attempts": attempt + 1,
            "rep_complete": 1,
            "ok": 1,
            **row,
        }
        write_meta(rd, meta)
        return meta
    except Exception as exc:  # noqa: BLE001
        meta = {
            "study": "S1",
            "nm": f"{n}-{m}",
            "n": n,
            "m": m,
            "N": N,
            "P": P,
            "rep": rep,
            "rep_complete": 0,
            "ok": 0,
            "error": str(exc)[:500],
            "sec": time.perf_counter() - t0,
        }
        write_meta(rd, meta)
        return meta


def collect_summary(raw_root: Path = RAW) -> pd.DataFrame:
    rows = []
    for mp in sorted(raw_root.glob("*/*/rep*/meta.json")):
        meta = json.loads(mp.read_text(encoding="utf-8"))
        rows.append(meta)
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="S1 dense SCRM-r recovery")
    ap.add_argument("--workers", type=int, default=1, help="fit workers (use 1; >1 slows each rep)")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", action="store_false", dest="resume")
    ap.add_argument("--smoke", action="store_true", help="1 nm, R=1, small P/N")
    ap.add_argument(
        "--pilot",
        action="store_true",
        help="8 nm, N=20, P=1000, --R reps (item-param trial)",
    )
    ap.add_argument("--R", type=int, default=None, help="reps per cell (overrides S1_R_PER_CELL)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    ensure_out_dirs()
    out = Path(args.out)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        n_list, p_list, r_cell = (10,), (500,), 1
        jobs = []
        n, m = 4, 2
        for rep in range(1):
            N, P = 10, 500
            rd = rep_path(raw, f"{n}-{m}", f"N{N}_P{P}", f"rep{rep:04d}")
            jobs.append(
                {
                    "n": n,
                    "m": m,
                    "N": N,
                    "P": P,
                    "rep": rep,
                    "rep_dir": str(rd),
                    "force_rerun": not args.resume,
                }
            )
    elif args.pilot:
        n_list, p_list = (20,), (1000,)
        r_cell = int(args.R) if args.R is not None else 3
        jobs = _job_list(
            raw_root=raw,
            r_per_cell=r_cell,
            n_list=n_list,
            p_list=p_list,
            resume=args.resume,
        )
    else:
        n_list, p_list, r_cell = S1_N_LIST, S1_P_LIST, S1_R_PER_CELL
        if args.R is not None:
            r_cell = int(args.R)
        jobs = _job_list(
            raw_root=raw,
            r_per_cell=r_cell,
            n_list=n_list,
            p_list=p_list,
            resume=args.resume,
        )

    nw = worker_count(args.workers, default=1)
    print(f"[S1] jobs={len(jobs)} workers={nw} out={out}", flush=True)
    t0 = time.perf_counter()
    r_cell_size = 1 if args.smoke else r_cell
    progress = ProgressReporter(
        "S1",
        len(jobs),
        log_path=out / "progress.log",
        cell_keys=s1_cell_key,
        cell_size=r_cell_size,
    )
    if jobs:
        if args.smoke or nw <= 1:
            for j in jobs:
                progress.note(_s1_worker(j))
        else:
            run_parallel(jobs, _s1_worker, max_workers=nw, desc="S1", on_result=progress.note)
    else:
        print("[S1] all jobs already done (resume)", flush=True)

    df = collect_summary(raw)
    df.to_csv(out / "recovery.csv", index=False)
    n_ok = int((df["ok"] == 1).sum()) if len(df) else 0
    progress.finish(f"csv={out/'recovery.csv'}")
    print_grouped_summary("S1", df, ["nm", "N", "P"], ["b_rmse", "r_g", "r_t", "empty_rate"])
    if len(df) and "converged" in df.columns:
        done = df[df.get("rep_complete", df.get("ok", 0)) == 1]
        if len(done):
            print(
                f"[S1] fit converged={done.converged.astype(int).sum()}/{len(done)} "
                f"({100.0 * done.converged.astype(int).mean():.1f}%)",
                flush=True,
            )
    print(f"[S1] done ok={n_ok}/{len(df)} elapsed={time.perf_counter()-t0:.1f}s → {out/'recovery.csv'}", flush=True)
    return 0 if n_ok > 0 or args.smoke else 1


if __name__ == "__main__":
    raise SystemExit(main())
