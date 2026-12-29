"""
Study 6 — person ρ × key proportion (focused nm grid).

Each rep: SCRM-r DGP (same as S1: ``simulate_scrm_r`` + ``S1_EMPTY_MAX`` L0 filter)
with rho_true ∈ {0, 0.3}; nm grid = ``S6_NM`` (4 focused cells).
paired nested fits M0 (est_cov=False) and M1 (est_cov=True).

Raw: output/sim/S6/raw/{nm}/rho{rho}/rep{rep:04d}/

  python -m sim.run_study6_rho_nm --workers 8
  python -m sim.run_study6_rho_nm --smoke
  python -m sim.analyze.s6_summary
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
    S6_N,
    S6_NM,
    S6_P,
    S6_R,
    S6_RHO_TRUE,
    homogeneous_design,
)
from paths import OUT_SIM, ensure_out_dirs, ensure_repo_on_path
from final_protocol import PROTOCOL_ID

ensure_repo_on_path()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sim.common.io import is_rep_done, rep_path, save_arrays, save_response_bundle, write_meta  # noqa: E402
from sim.common.parallel import bind_blas_single_thread, run_parallel, worker_count  # noqa: E402
from sim.common.progress import ProgressReporter, print_grouped_summary, s6_formatter  # noqa: E402
from sim.common.rep_supplement import supplement_rep_jobs  # noqa: E402
from sim.common.s6_recovery_fit import fit_s6_pair, nested_lrt, save_fit_dir, s6_rep_valid  # noqa: E402
from sim.common.fit_convergence import rep_complete, s6_rep_meta_convergence  # noqa: E402
from sim.dgp import simulate_scrm_r  # noqa: E402
from sim.sparse import rare_item_fraction  # noqa: E402

OUT = OUT_SIM / "S6"
RAW = OUT / "raw"


def _rho_tag(rho: float) -> str:
    return f"rho{rho:.1f}"


def _geom(n: int, m: int) -> Dict[str, float]:
    return {
        "key_ratio": float(m) / float(n),
        "abs_2m_n": float(abs(2 * m - n)),
    }


def _seed(n: int, m: int, rho: float, rep: int, attempt: int) -> int:
    return 60_000 + n * 10_000 + m * 1_000 + int(round(rho * 1000)) + rep * 10 + attempt


def _is_s6_rep_done(rd: Path) -> bool:
    if not is_rep_done(rd):
        return False
    try:
        meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if meta.get("estimation_protocol") != PROTOCOL_ID:
        return False
    return (rd / "fit_M0" / "meta.json").exists() and (rd / "fit_M1" / "meta.json").exists()


def _parse_nm_list(tokens: list[str] | None) -> tuple[tuple[int, int], ...] | None:
    """Parse ``4-2`` / ``4,2`` tokens; validate against NM_GRID."""
    if not tokens:
        return None
    allowed = {f"{n}-{m}": (n, m) for n, m in NM_GRID}
    out: list[tuple[int, int]] = []
    for tok in tokens:
        key = tok.replace(",", "-")
        if key not in allowed:
            raise ValueError(f"unknown nm {tok!r}; allowed: {sorted(allowed)}")
        out.append(allowed[key])
    return tuple(out)


def _job_list(
    *,
    raw_root: Path,
    nm_grid,
    rho_list: tuple[float, ...],
    r_per_cell: int,
    resume: bool,
) -> List[Dict[str, Any]]:
    jobs = []
    for n, m in nm_grid:
        for rho in rho_list:
            for rep in range(r_per_cell):
                rd = rep_path(raw_root, f"{n}-{m}", _rho_tag(rho), f"rep{rep:04d}")
                if resume and _is_s6_rep_done(rd):
                    continue
                jobs.append(
                    {
                        "n": n,
                        "m": m,
                        "rho_true": float(rho),
                        "N": S6_N,
                        "P": S6_P,
                        "rep": rep,
                        "rep_dir": str(rd),
                        "force_rerun": not resume,
                    }
                )
    return jobs


def _s6_cells(nm_grid, rho_list) -> List[Dict[str, Any]]:
    return [{"n": n, "m": m, "rho_true": float(rho)} for n, m in nm_grid for rho in rho_list]


def _s6_supplement_jobs(
    raw_root: Path,
    cells: List[Dict[str, Any]],
    target_r: int,
    N: int,
    P: int,
) -> List[Dict[str, Any]]:
    def cell_rep_dir(cell: Dict[str, Any]) -> Path:
        return raw_root / f"{cell['n']}-{cell['m']}" / _rho_tag(cell["rho_true"])

    def make_job(cell: Dict[str, Any], rep: int) -> Dict[str, Any]:
        n, m, rho = cell["n"], cell["m"], cell["rho_true"]
        rd = rep_path(raw_root, f"{n}-{m}", _rho_tag(rho), f"rep{rep:04d}")
        return {
            "n": n,
            "m": m,
            "rho_true": rho,
            "N": N,
            "P": P,
            "rep": rep,
            "rep_dir": str(rd),
            "force_rerun": True,
        }

    return supplement_rep_jobs(
        cells,
        cell_rep_dir=cell_rep_dir,
        target_r=target_r,
        valid_fn=s6_rep_valid,
        make_job=make_job,
    )


def _run_s6_jobs(jobs: List[Dict[str, Any]], worker_fn, nw: int, progress: ProgressReporter, *, smoke: bool) -> None:
    if not jobs:
        return
    if smoke or nw <= 1:
        for j in jobs:
            progress.note(worker_fn(j))
    else:
        run_parallel(jobs, worker_fn, max_workers=nw, desc="S6", on_result=progress.note)


def _s6_supplement_until(
    raw_root: Path,
    nm_grid,
    rho_list,
    target_r: int,
    N: int,
    P: int,
    worker_fn,
    nw: int,
    progress: ProgressReporter,
    *,
    smoke: bool = False,
    max_rounds: int = 50,
) -> int:
    cells = _s6_cells(nm_grid, rho_list)
    n_extra = 0
    for round_i in range(max_rounds):
        jobs = _s6_supplement_jobs(raw_root, cells, target_r, N, P)
        if not jobs:
            break
        print(f"[S6] supplement round {round_i + 1}: {len(jobs)} jobs", flush=True)
        _run_s6_jobs(jobs, worker_fn, nw, progress, smoke=smoke)
        n_extra += len(jobs)
    return n_extra


def _s6_cell_key(meta: Dict[str, Any]) -> str:
    return f"{meta.get('nm', '?')}|{meta.get('rho_true', '?')}"


def _s6_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    ensure_repo_on_path()
    bind_blas_single_thread(force=True)
    n, m, rho_true, N, P, rep = (
        job["n"],
        job["m"],
        float(job["rho_true"]),
        job["N"],
        job["P"],
        job["rep"],
    )
    rd = Path(job["rep_dir"])
    if _is_s6_rep_done(rd) and not job.get("force_rerun"):
        meta = json.loads((rd / "meta.json").read_text(encoding="utf-8"))
        return {"rep_complete": 1, "skipped": 1, "ok": 1, **{k: meta[k] for k in meta if k not in ("fits",)}}

    m_design, n_design, state_design = homogeneous_design(N, m, n)
    geom = _geom(n, m)
    t0 = time.perf_counter()
    try:
        sim = None
        seed = 0
        attempt = 0
        for attempt in range(S1_MAX_GEN_PER_REP):
            seed = _seed(n, m, rho_true, rep, attempt)
            sim = simulate_scrm_r(P, m_design, n_design, state_design, rho=rho_true, seed=seed)
            sp = rare_item_fraction(sim["response_index"], state_design)
            if sp["empty_rate"] <= S1_EMPTY_MAX:
                break
        else:
            raise RuntimeError(f"L0 not reached in {S1_MAX_GEN_PER_REP} attempts")

        fit_m0, fit_m1, row_m0, row_m1 = fit_s6_pair(
            P,
            N,
            m_design,
            n_design,
            state_design,
            sim["response_index"],
            sim["gamma"],
            sim["theta"],
            sim["params"],
            rho_true,
            m1_seed=_seed(n, m, rho_true, rep, 99),
        )
        nested = nested_lrt(row_m0, row_m1, rho_true)

        save_response_bundle(
            rd,
            response_index=sim["response_index"],
            gamma=sim["gamma"],
            theta=sim["theta"],
        )
        for i, p in enumerate(sim["params"]):
            save_arrays(rd, **{f"param_true_{i}": p})

        save_fit_dir(rd / "fit_M0", fit_m0, row_m0)
        save_fit_dir(rd / "fit_M1", fit_m1, row_m1)

        meta = {
            "study": "S6",
            "estimation_protocol": PROTOCOL_ID,
            "level": "rep",
            "dgp": sim.get("dgp", "SCRM-r"),
            "nm": f"{n}-{m}",
            "n": n,
            "m": m,
            "N": N,
            "P": P,
            "rep": rep,
            "rho_true": rho_true,
            "seed": seed,
            "n_gen_attempts": attempt + 1,
            "rep_complete": 1,
            "ok": 1,
            "sec": time.perf_counter() - t0,
            **geom,
            **nested,
            **s6_rep_meta_convergence(row_m0, row_m1),
            "empty_rate": row_m0["empty_rate"],
            "layer": row_m0["layer"],
            "q_item": row_m0["q_item"],
            "M0_r_g": row_m0["r_g"],
            "M0_r_t": row_m0["r_t"],
            "M1_r_g": row_m1["r_g"],
            "M1_r_t": row_m1["r_t"],
            "M1_rho_hat": row_m1["rho_hat"],
            "M1_rho_bias": row_m1["rho_bias"],
        }
        write_meta(rd, meta)
        return meta
    except Exception as exc:  # noqa: BLE001
        meta = {
            "study": "S6",
            "level": "rep",
            "nm": f"{n}-{m}",
            "n": n,
            "m": m,
            "N": N,
            "P": P,
            "rep": rep,
            "rho_true": rho_true,
            "rep_complete": 0,
            "ok": 0,
            "error": str(exc)[:500],
            "sec": time.perf_counter() - t0,
            **geom,
        }
        write_meta(rd, meta)
        return meta


def collect_rep_meta(raw_root: Path = RAW) -> pd.DataFrame:
    rows = []
    for mp in sorted(raw_root.glob("*/*/rep*/meta.json")):
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if meta.get("level") != "rep":
            continue
        rows.append(meta)
    return pd.DataFrame(rows)


def _warmup_numba_parent() -> None:
    """Compile shared SCRM kernels before worker processes start."""
    from estimators.scrm_r.lik_fast import warmup

    warmup()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="S6 person ρ × nm sensitivity")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", action="store_false", dest="resume")
    ap.add_argument("--smoke", action="store_true", help="1 nm, rho=0, R=1, small P/N")
    ap.add_argument("--R", type=int, default=None, help="reps per cell")
    ap.add_argument(
        "--nm",
        nargs="+",
        default=None,
        metavar="N-M",
        help="subset of nm cells, e.g. 4-2 4-3 (default: focused S6_NM grid)",
    )
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    ensure_out_dirs()
    bind_blas_single_thread(force=True)
    _warmup_numba_parent()
    out = Path(args.out)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        nm_grid = ((5, 2),)
        rho_list = (0.0,)
        r_cell = 1
        smoke_N, smoke_P = 10, 200
        jobs = []
        n, m = 5, 2
        rho = 0.0
        for rep in range(1):
            rd = rep_path(raw, f"{n}-{m}", _rho_tag(rho), f"rep{rep:04d}")
            jobs.append(
                {
                    "n": n,
                    "m": m,
                    "rho_true": rho,
                    "N": smoke_N,
                    "P": smoke_P,
                    "rep": rep,
                    "rep_dir": str(rd),
                    "force_rerun": True,
                }
            )
        worker_fn = _s6_worker
    else:
        nm_grid = _parse_nm_list(args.nm) or S6_NM
        rho_list = S6_RHO_TRUE
        r_cell = int(args.R) if args.R is not None else S6_R
        jobs = _job_list(
            raw_root=raw,
            nm_grid=nm_grid,
            rho_list=rho_list,
            r_per_cell=r_cell,
            resume=args.resume,
        )
        worker_fn = _s6_worker

    nw = worker_count(args.workers, default=1)
    nominal = len(nm_grid) * len(rho_list) * r_cell
    print(
        f"[S6] jobs={len(jobs)} nominal_cells={nominal} fits≈{len(jobs)*2} workers={nw} out={out}",
        flush=True,
    )
    t0 = time.perf_counter()
    progress = ProgressReporter(
        "S6",
        len(jobs),
        log_path=out / "progress.log",
        formatter=s6_formatter,
        cell_keys=_s6_cell_key,
        cell_size=r_cell,
    )
    if jobs:
        _run_s6_jobs(jobs, worker_fn, nw, progress, smoke=args.smoke)
    else:
        print("[S6] all jobs already done (resume)", flush=True)

    df = collect_rep_meta(raw)
    df.to_csv(out / "rep_meta.csv", index=False)
    n_ok = int((df["rep_complete"] == 1).sum()) if len(df) and "rep_complete" in df.columns else int((df["ok"] == 1).sum()) if len(df) else 0
    if len(df) and n_ok:
        valid_mask = (df.get("rep_complete", df.get("ok", 0)) == 1) & (df.get("nested_lrt_valid", 0) == 1)
        valid = df[valid_mask]
        n_fail = n_ok - len(valid)
        print(
            f"[S6] nested fit failures: {n_fail}/{n_ok} ({100.0 * n_fail / n_ok:.1f}%) "
            f"— analysis uses nested_lrt_valid=1 only",
            flush=True,
        )
    progress.finish(f"csv={out/'rep_meta.csv'}")
    if len(df) and n_ok:
        valid_df = df[valid_mask]
        cols = [c for c in ("M1_rho_hat", "M1_rho_bias", "reject_05", "correct_select_bic", "M0_r_g", "M1_r_g") if c in valid_df.columns]
        if len(valid_df):
            print_grouped_summary("S6 valid", valid_df, ["nm", "rho_true"], cols)
    print(f"[S6] done ok={n_ok}/{len(df)} elapsed={time.perf_counter()-t0:.1f}s → {out}", flush=True)

    if args.smoke and n_ok == 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
