"""
Backfill Fisher information (I, SE, κ_I, det) without refitting EM.

Usage:
  python -m analysis.fisher.backfill --study S4 --workers 8
  python -m analysis.fisher.backfill --study S3plus --workers 8
  python -m analysis.fisher.aggregate

Legacy:
  python -m sim.backfill_fisher_info ...
  python -m sim.analyze.fisher_metrics_summary
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from config import homogeneous_design
from paths import OUT_SIM, ensure_out_dirs, ensure_repo_on_path

ensure_repo_on_path()

from analysis.fisher.rebuild import has_param_bundle, rebuild_scrm_h_fit, rebuild_scrm_r_fit  # noqa: E402
from analysis.protocol.fit_suite import fit_scrm_h_protocol, fit_scrm_r_protocol  # noqa: E402
from analysis.fisher.info_se import info_se_table, l_series_info_compare  # noqa: E402
from sim.channel_plus.fit_bundle import fit_artifacts_complete, load_fit_bundle  # noqa: E402
from analysis.fisher.info_fields import has_info_fields, prefixed_info_fields  # noqa: E402
from sim.channel_plus.layout import RAW as S3_RAW  # noqa: E402
from sim.channel_plus.layout import analysis_job_list, load_rep_design, rep_fit_record  # noqa: E402
from sim.common.io import load_array, read_meta, save_arrays, save_fit_bundle, write_meta  # noqa: E402
from sim.common.parallel import bind_blas_single_thread, run_parallel, worker_count  # noqa: E402
from sim.dgp import simulate_scrm_r  # noqa: E402


def _s4_rep_dirs(raw: Path) -> List[Path]:
    out = []
    for mp in sorted(raw.glob("**/meta.json")):
        if mp.parent.name == "protocol":
            continue
        out.append(mp.parent)
    return out


def _s4_design(meta: Dict[str, Any]):
    n, m = int(meta["n"]), int(meta["m"])
    N = int(meta.get("N", 20))
    return homogeneous_design(N, m, n)


def _ensure_s4_response(rep_dir: Path, meta: Dict[str, Any]) -> np.ndarray:
    rep_dir = Path(rep_dir)
    ri_path = rep_dir / "response_index.npy"
    if ri_path.is_file():
        return load_array(rep_dir, "response_index")
    m_design, n_design, state_design = _s4_design(meta)
    P = int(meta["P"])
    seed = int(meta["seed"])
    sim = simulate_scrm_r(P, m_design, n_design, state_design, rho=0.0, seed=seed)
    ri = sim["response_index"]
    save_arrays(rep_dir, response_index=ri)
    return ri


def _fit_s4_model(
    model: str,
    rep_dir: Path,
    meta: Dict[str, Any],
    m_design,
    n_design,
    state_design,
    ri: np.ndarray,
) -> Dict[str, Any]:
    P, N = int(meta["P"]), int(meta["N"])
    if model == "SCRM-r":
        if has_param_bundle(rep_dir, ""):
            return rebuild_scrm_r_fit(rep_dir, m_design, n_design, state_design)
        fit = fit_scrm_r_protocol(P, N, m_design, n_design, state_design, ri, verbose=False)
        save_fit_bundle(rep_dir, fit, prefix="")
        return fit
    if has_param_bundle(rep_dir, "SCRM-h"):
        return rebuild_scrm_h_fit(rep_dir, m_design, n_design, state_design)
    fit = fit_scrm_h_protocol(P, N, m_design, n_design, state_design, ri, verbose=False)
    save_fit_bundle(rep_dir, fit, prefix="SCRM-h")
    return fit


def _info_se_done(proto_info: Path) -> bool:
    if not proto_info.is_file() or proto_info.stat().st_size == 0:
        return False
    try:
        df = pd.read_csv(proto_info)
    except Exception:  # noqa: BLE001
        return False
    if "model" not in df.columns:
        return False
    sub = df[df["model"].isin(["SCRM-r", "SCRM-h"])]
    if len(sub) != 2:
        return False
    kcol = "kappa_I" if "kappa_I" in sub.columns else "mean_abs_corr_I_gt"
    if kcol not in sub.columns:
        return False
    if sub[kcol].isna().any():
        return False
    if "fisher_se_error" in sub.columns and sub["fisher_se_error"].notna().any():
        return False
    return True


def backfill_s4_rep(rep_dir: Path) -> Dict[str, Any]:
    rep_dir = Path(rep_dir)
    meta = read_meta(rep_dir)
    m_design, n_design, state_design = _s4_design(meta)
    ri = _ensure_s4_response(rep_dir, meta)
    tag = f"S4_{meta.get('nm', 'cell')}_r{int(meta.get('rep', 0)):04d}"

    fits: Dict[str, Dict] = {}
    errors: List[str] = []
    refitted: List[str] = []
    for model in ("SCRM-r", "SCRM-h"):
        prefix = "" if model == "SCRM-r" else "SCRM-h"
        try:
            if not has_param_bundle(rep_dir, prefix):
                refitted.append(model)
            fits[model] = _fit_s4_model(model, rep_dir, meta, m_design, n_design, state_design, ri)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{model}: {exc}")

    proto = rep_dir / "protocol"
    proto.mkdir(parents=True, exist_ok=True)
    info = info_se_table(fits, response_index=ri, tag=tag, compute_psd=False)
    info.to_csv(proto / "info_se.csv", index=False)
    if "SCRM-r" in fits and "SCRM-h" in fits:
        lcmp = l_series_info_compare(fits, ri, state_design, tag=tag)
        lcmp.to_csv(proto / "l_series_info_compare.csv", index=False)

    fisher_ok = False
    if len(info):
        sub = info[info["model"].isin(["SCRM-r", "SCRM-h"])]
        kcol = "kappa_I" if "kappa_I" in sub.columns else "mean_abs_corr_I_gt"
        fisher_ok = len(sub) == 2 and kcol in sub.columns and sub[kcol].notna().all()
        if "fisher_se_error" in sub.columns and sub["fisher_se_error"].notna().any():
            fisher_ok = False

    return {
        "tag": tag,
        "ok": int(fisher_ok),
        "errors": errors,
        "refitted": refitted,
        "n_models": len(fits),
    }


def backfill_s3plus_rep(rep_dir: Path) -> Dict[str, Any]:
    from analysis.fisher.rebuild import attach_specs

    rep_dir = Path(rep_dir)
    meta = read_meta(rep_dir)
    if not meta.get("ok"):
        return {"ok": 0, "error": "fit not ok"}
    if not fit_artifacts_complete(rep_dir):
        return {"ok": 0, "error": "missing protocol bundles"}

    m_design, n_design, state_design = load_rep_design(meta)
    n_items = len(m_design)
    fit_r = attach_specs(load_fit_bundle(rep_dir, "SCRM-r", n_items=n_items), "SCRM-r", m_design, n_design, state_design)
    fit_a = attach_specs(load_fit_bundle(rep_dir, "SCRM-h", n_items=n_items), "SCRM-h", m_design, n_design, state_design)

    info: Dict[str, float] = {}
    try:
        info.update(prefixed_info_fields(fit_r, "info_r_", scrm_r=True))
    except Exception as exc:  # noqa: BLE001
        info["info_r_fisher_error"] = str(exc)[:200]
    try:
        info.update(prefixed_info_fields(fit_a, "info_a_", scrm_r=False))
    except Exception as exc:  # noqa: BLE001
        info["info_a_fisher_error"] = str(exc)[:200]

    rec = rep_fit_record(rep_dir)
    rec.update(info)
    write_meta(rep_dir, rec)
    ok = has_info_fields(rec) and "info_r_fisher_error" not in info and "info_a_fisher_error" not in info
    return {"ok": int(ok), "nm": meta.get("nm"), "rep": meta.get("rep"), **info}


def _worker(job: Dict[str, Any]) -> Dict[str, Any]:
    ensure_repo_on_path()
    bind_blas_single_thread(force=True)
    study = job["study"]
    rd = Path(job["rep_dir"])
    t0 = time.perf_counter()
    try:
        if study == "S4":
            out = backfill_s4_rep(rd)
        else:
            out = backfill_s3plus_rep(rd)
        out["sec"] = time.perf_counter() - t0
        return out
    except Exception as exc:  # noqa: BLE001
        return {"ok": 0, "error": str(exc)[:300], "sec": time.perf_counter() - t0}


def _s4_jobs(raw: Path, resume: bool) -> List[Dict[str, Any]]:
    jobs = []
    for rd in _s4_rep_dirs(raw):
        if resume and _info_se_done(rd / "protocol" / "info_se.csv"):
            continue
        jobs.append({"study": "S4", "rep_dir": str(rd)})
    return jobs


def _s3_jobs(raw: Path, resume: bool, smoke: bool, quick: bool, r_reps) -> List[Dict[str, Any]]:
    done_fn = (lambda rd: has_info_fields(rep_fit_record(rd))) if resume else (lambda _rd: False)
    jobs = analysis_job_list(raw, smoke=smoke, quick=quick, r_reps=r_reps, resume=resume, done_fn=done_fn)
    return [{"study": "S3plus", "rep_dir": j["rep_dir"]} for j in jobs]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Backfill Fisher metrics without EM refit")
    ap.add_argument("--study", choices=("S4", "S3plus", "both"), default="both")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", action="store_false", dest="resume")
    ap.add_argument("--smoke", action="store_true", help="S3plus only")
    ap.add_argument("--quick", action="store_true", help="S3plus only")
    ap.add_argument("--R", type=int, default=None, help="S3plus only")
    ap.add_argument("--s4-raw", type=Path, default=OUT_SIM / "S4" / "raw")
    ap.add_argument("--s4-max-jobs", type=int, default=None, help="limit S4 reps (debug/smoke)")
    ap.add_argument("--s3-raw", type=Path, default=S3_RAW)
    args = ap.parse_args(argv)

    ensure_out_dirs()
    bind_blas_single_thread(force=True)
    jobs: List[Dict[str, Any]] = []
    if args.study in ("S4", "both"):
        s4_jobs = _s4_jobs(Path(args.s4_raw), args.resume)
        if args.s4_max_jobs is not None:
            s4_jobs = s4_jobs[: int(args.s4_max_jobs)]
        jobs.extend(s4_jobs)
    if args.study in ("S3plus", "both"):
        jobs.extend(_s3_jobs(Path(args.s3_raw), args.resume, args.smoke, args.quick, args.R))

    nw = worker_count(args.workers, default=1)
    print(f"[backfill fisher] jobs={len(jobs)} workers={nw}", flush=True)
    if not jobs:
        print("[backfill fisher] nothing to do", flush=True)
        return 0

    if args.smoke or nw <= 1:
        results = [_worker(j) for j in jobs]
    else:
        results = run_parallel(jobs, _worker, max_workers=nw, desc="fisher-backfill")

    ok = sum(int(r.get("ok", 0)) for r in results)
    print(f"[backfill fisher] done ok={ok}/{len(results)}", flush=True)
    failed = [r for r in results if not r.get("ok")]
    if failed:
        sample = failed[0]
        print(f"[backfill fisher] first failure: {sample}", flush=True)
        n_refit = sum(1 for r in results if r.get("refitted"))
        if n_refit:
            print(f"[backfill fisher] note: {n_refit} reps required SCRM-r/h refit (no saved param_hat)", flush=True)
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
