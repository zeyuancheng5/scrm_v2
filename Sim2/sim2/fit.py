"""Stage 2 of the Sim2 pipeline: fit the four models, one task per model.

    python -m sim2.fit                        # every pending (replication, model)
    python -m sim2.fit --workers 176
    python -m sim2.fit --models 2D-NRM(unr)   # only one family
    python -m sim2.fit --cells 7 --reps 1     # one extrapolation cell

Backend: ``--backend auto|numba|native-c|numpy`` (default ``auto``).  ``numba`` is
the built-in JIT path and needs no compiler; ``native-c`` uses the C kernel built
by ``./build_native.sh``; ``numpy`` is the no-numba escape hatch.  The chosen
engine is written into the protocol id, so results from two engines can never be
silently pooled.

Scheduling (see ``sim2/scheduler.py``)

* unit of work = **one replication x one model**, so a slow 2D-NRM fit never holds
  up the other three models;
* tasks are submitted heaviest-first (LPT) to flatten the tail;
* workers are ``spawn``ed so no half-initialised BLAS/OpenMP state is inherited;
* at most ``2 x workers`` futures are outstanding at any moment.

Writes, per (replication, model), in the replication directory:

    fit_<model>.json         full record: convergence, IC, recovery, partial corrs
    theta_<model>.npy        (P, 2) EAP scores
    params_<model>_<i>.npy   fitted item parameters

Each worker writes only files belonging to its own model, so two workers fitting
different models of the same replication never touch the same path.  The
per-replication ``fit_models.csv`` is derived by ``sim2.summarize`` afterwards.

Resume granularity is (replication, model).  A crash, an OOM kill or a Ctrl-C
therefore costs at most the models that were in flight; rerunning the same command
redoes exactly those.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import paths  # noqa: F401  (pins BLAS + vendored estimators on sys.path)

import numpy as np  # noqa: E402

import config_sim2 as C  # noqa: E402
import protocol_sim2 as PR  # noqa: E402
from sim2 import backend  # noqa: E402

from sim2 import layout  # noqa: E402
from sim2.runner import ProgressReporter  # noqa: E402
from sim2.scheduler import default_workers, run_pool, start_method  # noqa: E402


# --------------------------------------------------------------------------- worker
def _fit_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """One (replication, model) fit.  Module-level so it survives pickling."""
    # Everything is imported inside the worker: this function runs in a spawned
    # process, and importing at module scope would load the estimator stack into
    # the parent as well, which is wasted work and muddies the thread pinning.
    import paths as _paths  # noqa: F401,F811
    try:
        import blas_guard  # type: ignore

        blas_guard.pin_blas_threads(force=True)
    except Exception:  # noqa: BLE001
        pass
    try:
        from sim2.guards import pin_threads as _pin

        _pin(force=True)
    except Exception:  # noqa: BLE001
        pass

    import numpy as _np

    from sim2 import layout as _layout
    from sim2 import storage as _st
    from sim2.dgp import homogeneous_design as _design
    from sim2.estimate import fit_model as _fit
    from sim2.metrics import (
        ic_from_loglik as _ic,
        person_observed_summaries as _obs,
        recovery_metrics as _rec,
        s_channel_recovery as _crec,
    )
    from estimators.scrm_r.models_ar import make_scrm_r_specs as _true_specs

    rd = Path(task["rep_dir"])
    model = str(task["model"])
    resume = bool(task.get("resume", True))

    # ---- resume check (cheap: one small json) ------------------------------
    if resume and _layout.is_model_done(rd, model):
        return {"ok": 1, "skipped": 1, "stage": "fit",
                "model": model, "rep_dir": str(rd),
                "nm": task.get("nm"), "kappa_s": task.get("kappa_s"),
                "kappa_r": task.get("kappa_r"), "rep": task.get("rep")}

    # ---- R / mirt branch ---------------------------------------------------
    # Dispatched here rather than in estimate.py: the R models do not share the
    # EM machinery at all, and keeping them out of that module keeps it a pure
    # "four Python fitters" module.
    if model in C.R_MODELS:
        from sim2.rfit import fit_r_model as _fit_r

        return _fit_r(task, resume=False)

    meta = _layout.read_json(_layout.meta_path(rd))
    if not bool(meta.get("ok", 0)):
        return {
            "ok": 0, "stage": "fit_failed", "rep_dir": str(rd), "model": model,
            "nm": task.get("nm"), "kappa_s": task.get("kappa_s"),
            "kappa_r": task.get("kappa_r"), "rep": task.get("rep"),
            "error": "data meta.json missing or ok=0",
        }

    P = int(meta["P"])
    N = int(meta["N"])
    m_design, n_design, state_design = _design(N, int(meta["m"]), int(meta["n"]))

    from sim2 import storage as _st

    resp = _np.load(rd / _st.RESPONSE).astype(_np.int64)
    gamma_true = _np.load(rd / _st.GAMMA)
    theta_true = _np.load(rd / _st.THETA_TRUE)

    t0 = time.perf_counter()
    out = _fit(model, P, N, m_design, n_design, state_design, resp)
    base = {
        "study": "Sim2",
        "stage": "fit",
        "protocol": PR.PROTOCOL_ID,
        "protocol_fingerprint": PR.protocol_fingerprint(),
        "nm": meta["nm"],
        "n": int(meta["n"]),
        "m": int(meta["m"]),
        "kappa_s": float(meta["kappa_s"]),
        "kappa_r": float(meta["kappa_r"]),
        "rep": int(meta["rep"]),
        "seed": int(meta.get("seed", -1)),
        "P": P,
        "N": N,
        "rep_dir": str(rd),
        "model": model,
    }

    if not out["ok"]:
        rec = {**base, "ok": 0, "converged": 0,
               "error": out.get("error", ""),
               "runtime_sec": float(out.get("runtime_sec", time.perf_counter() - t0))}
        _layout.write_json(_layout.model_json_path(rd, model), rec)
        return rec

    theta = out["theta"]
    obs = _obs(resp, state_design)
    met = _rec(phi_hat=theta[:, 0], theta_hat=theta[:, 1],
               gamma_true=gamma_true, theta_true=theta_true, obs=obs)

    # item-level s-channel recovery; NaN for 2D-NRM (it has no s channel at all)
    true_specs = _true_specs(m_design, n_design, state_design)
    truth_items = _st.load_truth_item_params(rd)
    ch_rows: List[Dict[str, float]] = []
    for i in range(min(N, len(truth_items))):
        d = _crec(out["params"][i], out["specs"][i], truth_items[i], true_specs[i])
        if not _np.isnan(d["rmse_A_s"]):
            ch_rows.append(d)
    if ch_rows:
        chan = {k: float(_np.mean([d[k] for d in ch_rows])) for k in ch_rows[0]}
    else:
        chan = {k: float("nan") for k in
                ("rmse_A_s", "corr_A_s", "rel_rmse_A_s", "span_A_s_true")}

    tag = _layout.model_tag(model)
    _st.save_model(rd, tag, theta=theta, params=out["params"])

    ic = _ic(out["loglik"], out["q"], P)
    rec = {
        **base,
        "ok": 1,
        "converged": int(out["converged"]),
        "stop_reason": out["stop_reason"],
        "n_iter": int(out["n_iter"]),
        "quadrature": out["quadrature"],
        "backend": str(PR.BACKEND),
        "q": int(out["q"]),
        "rho": float(out["rho"]),
        "est_cov": int(bool(out.get("est_cov", False))),
        "loglik": float(out["loglik"]),
        "neg2LL": float(ic["neg2LL"]),
        "AIC": float(ic["AIC"]),
        "BIC": float(ic["BIC"]),
        "CAIC": float(ic["CAIC"]),
        **{k: float(v) for k, v in met.items()},
        **{k: float(v) for k, v in chan.items()},
        "runtime_sec": float(out["runtime_sec"]),
        "error": "",
    }
    _layout.write_json(_layout.model_json_path(rd, model), rec)
    return rec


# --------------------------------------------------------------------------- CLI
def _select_cli_models(names: Sequence[str]) -> tuple:
    if not names:
        return C.MODELS
    # permit the shell-friendly spellings
    alias = {"2D-NRM": "2D-NRM(unr)", "2dnrm": "2D-NRM(unr)",
             "linear": "SCRM-Linear", "2d-nrm": "2D-NRM(unr)",
             "scrmh": "SCRM-h", "scrm-h": "SCRM-h", "scrm": "SCRM",
             "2pl": "DI-2PL", "di2pl": "DI-2PL", "di-2pl": "DI-2PL",
             "gpcm": "TF-GPCM", "tfgpcm": "TF-GPCM", "tf-gpcm": "TF-GPCM",
             "nrm-uni": "NRM", "unidim-nrm": "NRM"}
    out = []
    for n in names:
        n2 = alias.get(n, n)
        if n2 not in C.MODELS:
            raise SystemExit(f"unknown model {n!r}; choose from {C.MODELS}")
        out.append(n2)
    # keep the canonical order so logs are stable regardless of argument order
    return tuple(m for m in C.MODELS if m in set(out))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Sim2 stage 2: fit the four models")
    ap.add_argument("--workers", type=int, default=0,
                    help="0 = auto (nproc-16, cap 176); env SIM2_WORKERS overrides")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", action="store_false", dest="resume")
    ap.add_argument("--models", nargs="*", default=[], help="subset of models")
    ap.add_argument("--cells", type=int, nargs="*",
                    default=list(C.KAPPA_CELLS_RUN),
                    help="indices into KAPPA_CELLS "
                         f"(default: the 7 remaining cells {list(C.KAPPA_CELLS_RUN)}; "
                         "pass all indices for the complete 4x4)")
    ap.add_argument("--reps", type=int, default=C.R_REPS)
    ap.add_argument("--nm", nargs="*", default=None, help="e.g. --nm 4-2")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after N tasks (for the server test battery)")
    ap.add_argument("--prewarm", action="store_true", default=True,
                    help="compile numba kernels before starting workers (default on)")
    ap.add_argument("--no-prewarm", action="store_false", dest="prewarm")
    ap.add_argument("--backend", default=None, choices=list(backend.CHOICES),
                    help="numeric kernel: auto (default) | numba | native-c | numpy. "
                         "Overrides the SIM2_BACKEND / SIM2_NATIVE environment variables.")
    args = ap.parse_args(argv)

    # Resolve the numeric backend FIRST: it must be settled (and pushed into the
    # environment) before any worker process is spawned, or different workers
    # could end up on different engines.
    bkinfo = backend.apply(args.backend)
    print(f"[Sim2 fit] {backend.describe(bkinfo)}", flush=True)
    if bkinfo["effective"] != PR.BACKEND:
        import importlib

        importlib.reload(PR)

    paths.ensure_dirs()
    out_root = Path(args.out) if args.out is not None else paths.OUTPUT
    raw_root = out_root / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)
    log_dir = out_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # ---- disk guard --------------------------------------------------------
    # The whole design is ~0.6 GB, so this is a "you mounted the wrong volume"
    # check, not a capacity planner: it fires when free space cannot hold even a
    # quarter of the remaining work, which is the only case where finding out at
    # rep 3400 would actually hurt.
    try:
        import shutil as _shutil

        from tools.disk_budget import projected as _projected

        free = _shutil.disk_usage(raw_root).free
        need = _projected()["per_rep_bytes"] * max(1, len(args.models or C.MODELS))
        if free < need * 8:
            print(f"[Sim2 fit] [警告] {raw_root} 只剩 {free / 1024 ** 3:.2f} GB；"
                  f"一个 rep 约 {_projected()['per_rep_bytes'] / 1024:.0f} KB。"
                  f"跑之前先确认卷没挂错。", flush=True)
    except Exception:  # noqa: BLE001  (a guard must never break the run)
        pass

    models = _select_cli_models(args.models)

    # An R model that cannot run must fail loudly *before* the pool starts, not as
    # 3600 identical error records.  The Python four are unaffected, so this is a
    # stop-and-fix message, not a skip.
    r_models = [m for m in models if m in C.R_MODELS]
    if r_models:
        from sim2.rfit import mirt_available

        probe = mirt_available()
        if probe["available"]:
            print(f"[Sim2 fit] R/mirt 就绪：{probe['rscript']}  mirt {probe['mirt']}"
                  f"（模型的 R 进程随 worker 常驻，最多 {len(r_models)} 个模型 x 每次一个）",
                  flush=True)
        else:
            raise SystemExit(
                "要求拟合 R 模型 " + ",".join(r_models) + "，但 mirt 不可用："
                + str(probe.get("error")) +
                "\n  装 R 与 mirt： apt install r-base && Rscript -e "
                "'install.packages(\"mirt\")'" +
                "\n  只想跑 Python 四个模型： --models SCRM SCRM-h SCRM-Linear "
                "'2D-NRM(unr)'"
            )

    if args.nm:
        nm_cells = tuple((int(a), int(b)) for a, b in (t.split("-") for t in args.nm))
    else:
        nm_cells = C.NM_CELLS

    if args.cells:
        picked = []
        for idx in args.cells:
            if not (0 <= idx < len(C.KAPPA_CELLS)):
                raise SystemExit(f"--cells index {idx} out of range")
            picked.append(C.KAPPA_CELLS[idx])
        kappa_cells = tuple(picked)
    else:
        kappa_cells = C.run_kappa_cells()

    tasks = layout.fit_tasks(
        nm_cells=nm_cells, kappa_cells=kappa_cells, reps=args.reps,
        models=models, resume=args.resume, raw_root=raw_root,
    )
    if args.limit > 0:
        tasks = tasks[: args.limit]

    from sim2.runner import worker_count

    nw = worker_count(args.workers, default=default_workers())
    print(
        f"[Sim2 fit] models={','.join(models)} pending_tasks={len(tasks)} "
        f"workers={nw} start_method={start_method()} "
        f"protocol={PR.PROTOCOL_ID}",
        flush=True,
    )
    if not tasks:
        print("[Sim2 fit] nothing to do (every requested model is already fitted)", flush=True)
        return 0

    if args.prewarm:
        from sim2.warm import cache_is_warm, prewarm

        if cache_is_warm():
            print("[Sim2 fit] numba 缓存已存在，跳过预热", flush=True)
        else:
            print("[Sim2 fit] 预热 numba 内核（只做一次，之后所有 worker 复用缓存）", flush=True)
            prewarm(verbose=True)

    progress = ProgressReporter("Sim2-fit", len(tasks), log_path=log_dir / "fit.log",
                                n_workers=nw, tasks=tasks)
    t0 = time.perf_counter()
    out = run_pool(tasks, _fit_task, n_workers=nw, on_result=progress.note, label="Sim2-fit")
    progress.finish(f"raw={raw_root}")

    results = out["results"]
    bad = [r for r in results if not bool(r.get("ok", 0))]
    skipped = sum(1 for r in results if r.get("skipped"))
    wall = out["wall"]

    print(f"[Sim2 fit] wall={wall:.1f}s  done={len(results)}  skipped={skipped}  "
          f"failed={len(bad)}  crashed={len(out['crashed'])}", flush=True)
    if len(results) - skipped:
        print(f"[Sim2 fit] 平均每个已做任务 {wall / max(1, len(results) - skipped):.1f}s "
              f"（并行 {nw} 进程）", flush=True)
    if bad:
        print(f"[Sim2 fit] FAILED tasks: {len(bad)}", flush=True)
        for r in bad[:10]:
            print(f"    {r.get('nm')} k=({r.get('kappa_s')},{r.get('kappa_r')}) "
                  f"rep={r.get('rep')} {r.get('model')} :: {str(r.get('error'))[:200]}",
                  flush=True)
    if out["crashed"]:
        print(f"[Sim2 fit] {len(out['crashed'])} 个任务因进程池异常未完成，"
              f"重跑同一条命令即可补齐。", flush=True)

    return 0 if (not bad and not out["crashed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
