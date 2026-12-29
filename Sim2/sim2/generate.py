"""Stage 1 of the Sim2 pipeline: draw replications and write them to disk.

    python -m sim2.generate --workers 40
    python -m sim2.generate --smoke          # 1 cell x 2 reps, tiny P
    python -m sim2.generate --cells 0 5      # only those KAPPA_CELLS indices
    python -m sim2.generate --no-resume      # regenerate everything

Resumable: a rep whose ``meta.json`` says ``ok=1`` and whose data files are all
present is skipped.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Import order matters: this pins BLAS single-thread before numpy loads.
import paths  # noqa: F401

from sim2.runner import ProgressReporter, run_parallel, worker_count  # noqa: E402

import config_sim2 as C  # noqa: E402
import protocol_sim2 as PR  # noqa: E402

from sim2 import layout  # noqa: E402
from sim2 import storage  # noqa: E402
from sim2.dgp import homogeneous_design, simulate_scrm_r_channels  # noqa: E402


def _generate_one(job: Dict[str, Any]) -> Dict[str, Any]:
    """Worker: draw one replication and persist it.  Must be import-safe in a pool."""
    import paths as _paths  # noqa: F401,F811
    from sim2.runner import bind_blas_single_thread

    bind_blas_single_thread()

    from sim2 import layout as _layout
    from sim2 import storage as _st
    from sim2.dgp import homogeneous_design as _design, simulate_scrm_r_channels as _sim

    import numpy as np

    rd = Path(job["rep_dir"])
    n, m = int(job["n"]), int(job["m"])
    ks, kr = float(job["kappa_s"]), float(job["kappa_r"])
    rep = int(job["rep"])
    seed = int(job["seed"])

    if bool(job.get("resume", True)) and _layout.is_data_done(rd):
        meta = _layout.read_json(_layout.meta_path(rd))
        meta["skipped"] = 1
        return meta

    P = int(job.get("P", C.P_PERSONS))
    N = int(job.get("N", C.N_ITEMS))
    m_design, n_design, state_design = _design(N, m, n)

    t0 = time.perf_counter()
    try:
        sim = _sim(
            P, m_design, n_design, state_design, seed,
            kappa_s=ks, kappa_r=kr,
        )
        _st.save_data(
            rd,
            response_index=sim["response_index"].astype(C.RESPONSE_DTYPE),
            gamma=sim["gamma"],
            theta=sim["theta"],
            params=sim["params"],
            params_full=sim["params_full"],
        )

        meta = {
            "study": "Sim2",
            "stage": "data",
            "ok": 1,
            "model": "data-gen",
            "protocol": PR.DATA_PROTOCOL_ID,
            "protocol_fingerprint": PR.protocol_fingerprint(),
            "dgp": sim["dgp"],
            "nm": job["nm"],
            "n": n,
            "m": m,
            "kappa_s": ks,
            "kappa_r": kr,
            "rho_true": float(sim["rho"]),
            "N": N,
            "P": P,
            "rep": rep,
            "seed": seed,
            "S_per_item": int(sim["specs"][0].S),
            "param_len": int(np.asarray(sim["params"][0]).size),
            "storage": "stacked",          # param_true/param_full are (N, K), not per-item
            "delta_lo": C.DGP_DELTA_LO,
            "delta_hi": C.DGP_DELTA_HI,
            "sec_gen": round(time.perf_counter() - t0, 4),
        }
        _layout.write_json(_layout.meta_path(rd), meta)
        return meta
    except Exception as exc:  # noqa: BLE001
        meta = {
            "study": "Sim2",
            "stage": "data_failed",
            "ok": 0,
            "model": "data-gen",
            "nm": job.get("nm"),
            "n": n,
            "m": m,
            "kappa_s": ks,
            "kappa_r": kr,
            "N": int(job.get("N", C.N_ITEMS)),
            "P": int(job.get("P", C.P_PERSONS)),
            "rep": rep,
            "seed": seed,
            "error": f"{type(exc).__name__}: {exc}"[:500],
            "sec_gen": round(time.perf_counter() - t0, 4),
        }
        try:
            _layout.write_json(_layout.meta_path(rd), meta)
        except Exception:  # noqa: BLE001
            pass
        return meta


def _select_cells(cells: List[int]) -> Tuple[Tuple[float, float], ...]:
    if not cells:
        return C.run_kappa_cells()
    picked = []
    for idx in cells:
        if not (0 <= idx < len(C.KAPPA_CELLS)):
            raise SystemExit(
                f"--cells index {idx} out of range 0..{len(C.KAPPA_CELLS) - 1}"
            )
        picked.append(C.KAPPA_CELLS[idx])
    return tuple(picked)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Sim2 stage 1: generate replications")
    ap.add_argument("--workers", type=int, default=0, help="process count (0 = auto)")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", action="store_false", dest="resume")
    ap.add_argument("--cells", type=int, nargs="*",
                    default=list(C.KAPPA_CELLS_RUN),
                    help="indices into KAPPA_CELLS "
                         f"(default: the 7 remaining cells {list(C.KAPPA_CELLS_RUN)}; "
                         "pass all indices for the complete 4x4)")
    ap.add_argument("--reps", type=int, default=C.R_REPS)
    ap.add_argument("--nm", nargs="*", default=None, help="e.g. --nm 4-2 4-3")
    ap.add_argument("--smoke", action="store_true",
                    help="1 cell x 2 reps x P=120 (fast end-to-end check)")
    ap.add_argument("--out", type=Path, default=None)
    # ``--backend`` is accepted (and ignored) so that ``run_sim2_all.sh --backend X``
    # can pass one argument list to every stage without generate choking on it.
    ap.add_argument("--backend", default=None,
                    help="ignored here: generating data does not use a numeric backend")
    args = ap.parse_args(argv)

    paths.ensure_dirs()
    if args.out is not None:
        out_root = Path(args.out)
    elif args.smoke:
        # never let a smoke run contaminate the real tree: it writes under output/_smoke
        out_root = paths.OUTPUT / "_smoke"
    else:
        out_root = paths.OUTPUT
    raw_root = out_root / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)

    if args.nm:
        nm_cells = []
        for tag in args.nm:
            a, b = tag.split("-")
            nm_cells.append((int(a), int(b)))
        nm_cells = tuple(nm_cells)
    else:
        nm_cells = C.NM_CELLS

    if args.smoke:
        kappa_cells = (C.KAPPA_CELLS[2],)      # (1.0, 1.0): the reference cell
        reps = min(2, args.reps)
        P = 120
        N = C.N_ITEMS
    else:
        kappa_cells = _select_cells(args.cells)
        reps = args.reps
        P = C.P_PERSONS
        N = C.N_ITEMS

    jobs = layout.data_jobs(
        nm_cells=nm_cells, kappa_cells=kappa_cells, reps=reps,
        resume=args.resume, raw_root=raw_root,
    )
    for j in jobs:
        j["P"] = P
        j["N"] = N
        j["resume"] = bool(args.resume)
        # Progress lines print one "model" column; generation has no model, and
        # leaving the field empty used to print a bare "?" which looked like an
        # error.  Label it explicitly so the log reads unambiguously.
        j["model"] = "data-gen"

    nw = worker_count(args.workers, default=min(4, len(jobs) or 1))
    plan = layout.count_expected(nm_cells=nm_cells, kappa_cells=kappa_cells, reps=reps)
    print(
        f"[Sim2 gen] nm={plan['nm']} cells={plan['cells']} reps={plan['reps']} "
        f"datasets={plan['datasets']} pending_jobs={len(jobs)} workers={nw} "
        f"P={P} N={N} data_protocol={PR.DATA_PROTOCOL_ID}",
        flush=True,
    )
    if not jobs:
        print("[Sim2 gen] nothing to do (all replications already generated)", flush=True)
        return 0

    progress = ProgressReporter("Sim2-gen", len(jobs), log_path=paths.LOGS / "generate.log")
    t0 = time.perf_counter()
    results = run_parallel(jobs, _generate_one, max_workers=nw, on_result=progress.note)
    progress.finish(f"raw={raw_root}")

    bad = [r for r in results if not bool(r.get("ok", 0))]
    gen_index = paths.TABLES / "gen_index.csv"
    try:
        import pandas as pd

        pd.DataFrame(results).to_csv(gen_index, index=False)
    except Exception as exc:  # noqa: BLE001  (index is a convenience, not a requirement)
        print(f"[Sim2 gen] could not write {gen_index}: {exc}", flush=True)

    print(f"[Sim2 gen] total elapsed {time.perf_counter() - t0:.1f}s", flush=True)
    if bad:
        print(f"[Sim2 gen] FAILED replications: {len(bad)} (see meta.json stage=data_failed)",
              flush=True)
        for r in bad[:10]:
            print(f"    nm={r.get('nm')} k=({r.get('kappa_s')},{r.get('kappa_r')}) "
                  f"rep={r.get('rep')} :: {r.get('error')}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
