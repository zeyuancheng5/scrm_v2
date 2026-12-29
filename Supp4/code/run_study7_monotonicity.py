"""Study 7 — sensitivity to local violations of channel monotonicity.

Design: homogeneous (n, m)=(4, 2), 20 items, 1,000 examinees, rho=0.
Each replication uses common item parameters and person traits across three
conditions. The violation conditions swap the two middle adjacent levels of
the selected channel within every item. This preserves the channel values and
their zero sum while introducing a local decrease that cannot be removed by a
global polarity reversal.

Raw output: results/raw/S7/raw/{condition}/4-2/N20_P1000/rep####/
Summaries:  results/raw/S7/*.csv
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from config import (
    S1_EMPTY_MAX,
    S1_MAX_GEN_PER_REP,
    S7_CONDITIONS,
    S7_N,
    S7_NM,
    S7_P,
    S7_R,
    homogeneous_design,
)
from final_protocol import PROTOCOL_ID
from paths import ROOT, ensure_repo_on_path

ensure_repo_on_path()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from estimators.scrm_r.fisher import item_probs  # noqa: E402
from estimators.scrm_r.models_ar import make_scrm_r_specs  # noqa: E402
from sim.common.io import (  # noqa: E402
    is_rep_done,
    rep_path,
    save_arrays,
    save_response_bundle,
    write_meta,
)
from sim.common.parallel import bind_blas_single_thread, run_parallel, worker_count  # noqa: E402
from sim.common.recovery_fit import fit_scrm_r_recovery, save_recovery_fit_artifacts  # noqa: E402
from sim.dgp.dgp_scrm_r import draw_person_traits  # noqa: E402
from sim.dgp.dgp_scrm_r_ar import draw_item_beta_ar  # noqa: E402
from sim.sparse import rare_item_fraction  # noqa: E402

OUT = ROOT.parent / "Supplement_4_Zero_Increments" / "generated"
RAW = OUT / "raw"


def _seed(rep: int, attempt: int) -> int:
    return 7_000_000 + rep * 1_000 + attempt


def _response_seed(rep: int, attempt: int, condition_index: int) -> int:
    return 7_500_000 + rep * 10_000 + attempt * 10 + condition_index


def _swap_middle_adjacent(values: np.ndarray) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64).copy()
    if out.size < 2:
        return out
    left = (out.size - 1) // 2
    out[left], out[left + 1] = out[left + 1], out[left]
    return out


def apply_condition(params, specs, condition: str):
    """Return copied item parameters under one S7 condition."""
    if condition not in S7_CONDITIONS:
        raise ValueError(f"unknown S7 condition: {condition}")
    out = []
    for beta, spec in zip(params, specs):
        changed = np.asarray(beta, dtype=np.float64).copy()
        if condition == "s_local_reversal":
            changed[spec.A_slice] = _swap_middle_adjacent(changed[spec.A_slice])
        elif condition == "r_local_reversal":
            changed[spec.R_slice] = _swap_middle_adjacent(changed[spec.R_slice])
        out.append(changed)
    return out


def _simulate_responses(specs, params, gamma, theta, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    response_index = np.zeros((gamma.size, len(specs)), dtype=np.int64)
    for item_index, (spec, beta) in enumerate(zip(specs, params)):
        probabilities = item_probs(spec, beta, gamma, theta)
        uniforms = rng.random(gamma.size)
        cumulative = np.cumsum(probabilities, axis=1)
        response_index[:, item_index] = np.sum(
            uniforms[:, None] > cumulative, axis=1
        ).astype(np.int64)
    return response_index


def channel_diagnostics(params, specs, prefix: str) -> dict[str, float]:
    """Summarize adjacent differences in both channel sequences."""
    result: dict[str, float] = {}
    for label, slice_name in (("s", "A_slice"), ("r", "R_slice")):
        differences = np.concatenate(
            [np.diff(np.asarray(beta)[getattr(spec, slice_name)]) for beta, spec in zip(params, specs)]
        )
        negative = differences[differences < -1e-10]
        result[f"{prefix}_{label}_min_diff"] = float(np.min(differences))
        result[f"{prefix}_{label}_negative_n"] = int(negative.size)
        result[f"{prefix}_{label}_negative_mean_abs"] = (
            float(np.mean(np.abs(negative))) if negative.size else 0.0
        )
        result[f"{prefix}_{label}_boundary_n"] = int(np.sum(differences <= 1e-6))
    return result


def _rep_dirs(raw_root: Path, rep: int) -> dict[str, Path]:
    n, m = S7_NM
    return {
        condition: rep_path(
            raw_root,
            condition,
            f"{n}-{m}",
            f"N{S7_N}_P{S7_P}",
            f"rep{rep:04d}",
        )
        for condition in S7_CONDITIONS
    }


def _job_done(raw_root: Path, rep: int) -> bool:
    return all(is_rep_done(path) for path in _rep_dirs(raw_root, rep).values())


def _worker(job: dict[str, Any]) -> list[dict[str, Any]]:
    ensure_repo_on_path()
    bind_blas_single_thread(force=True)
    rep = int(job["rep"])
    raw_root = Path(job["raw_root"])
    rep_dirs = _rep_dirs(raw_root, rep)
    if not job.get("force_rerun") and all(is_rep_done(path) for path in rep_dirs.values()):
        return [json.loads((path / "meta.json").read_text(encoding="utf-8")) for path in rep_dirs.values()]

    n, m = S7_NM
    m_design, n_design, state_design = homogeneous_design(S7_N, m, n)
    specs = make_scrm_r_specs(m_design, n_design, state_design)
    started = time.perf_counter()

    try:
        for attempt in range(S1_MAX_GEN_PER_REP):
            rng = np.random.default_rng(_seed(rep, attempt))
            base_params = [draw_item_beta_ar(spec, rng) for spec in specs]
            gamma, theta = draw_person_traits(S7_P, 0.0, rng)
            condition_data = {}
            acceptable = True
            for condition_index, condition in enumerate(S7_CONDITIONS):
                true_params = apply_condition(base_params, specs, condition)
                response_index = _simulate_responses(
                    specs,
                    true_params,
                    gamma,
                    theta,
                    _response_seed(rep, attempt, condition_index),
                )
                sparse = rare_item_fraction(response_index, state_design)
                condition_data[condition] = (true_params, response_index, sparse)
                if sparse["empty_rate"] > S1_EMPTY_MAX:
                    acceptable = False
                    break
            if acceptable:
                break
        else:
            raise RuntimeError(f"L0 not reached jointly in {S1_MAX_GEN_PER_REP} attempts")

        rows = []
        for condition in S7_CONDITIONS:
            condition_started = time.perf_counter()
            true_params, response_index, sparse = condition_data[condition]
            fit_light, fit_row = fit_scrm_r_recovery(
                S7_P,
                S7_N,
                m_design,
                n_design,
                state_design,
                response_index,
                gamma,
                theta,
                true_params,
            )
            rep_dir = rep_dirs[condition]
            save_response_bundle(
                rep_dir,
                response_index=response_index,
                gamma=gamma,
                theta=theta,
                meta={},
            )
            save_arrays(rep_dir, gamma_hat=fit_light["gamma"], theta_hat=fit_light["theta"])
            for item_index, beta in enumerate(true_params):
                save_arrays(rep_dir, **{f"param_true_{item_index}": beta})
                save_arrays(rep_dir, **{f"param_hat_{item_index}": fit_light["params"][item_index]})

            row = {
                "study": "S7",
                "estimation_protocol": PROTOCOL_ID,
                "dgp": "SCRM-r direct levels",
                "fit": "SCRM-r monotone",
                "condition": condition,
                "violation_channel": (
                    "s" if condition.startswith("s_") else "r" if condition.startswith("r_") else "none"
                ),
                "violation_operation": "middle_adjacent_swap" if condition != "monotone" else "none",
                "nm": f"{n}-{m}",
                "n": n,
                "m": m,
                "N": S7_N,
                "P": S7_P,
                "rho_true": 0.0,
                "rep": rep,
                "seed": _seed(rep, attempt),
                "response_seed": _response_seed(rep, attempt, S7_CONDITIONS.index(condition)),
                "n_gen_attempts": attempt + 1,
                "rep_complete": 1,
                "ok": 1,
                "paired_design": 1,
                "condition_sec": time.perf_counter() - condition_started,
                **fit_row,
                **channel_diagnostics(true_params, specs, "true"),
                **channel_diagnostics(fit_light["params"], fit_light["specs"], "hat"),
            }
            row["r_gamma_with_true_theta"] = float(np.corrcoef(fit_light["gamma"], theta)[0, 1])
            row["r_theta_with_true_gamma"] = float(np.corrcoef(fit_light["theta"], gamma)[0, 1])
            save_recovery_fit_artifacts(rep_dir, fit_light, fit_row, n_items=S7_N)
            write_meta(rep_dir, row)
            rows.append(row)
        return rows
    except Exception as exc:  # noqa: BLE001
        rows = []
        for condition, rep_dir in rep_dirs.items():
            row = {
                "study": "S7",
                "condition": condition,
                "nm": f"{n}-{m}",
                "n": n,
                "m": m,
                "N": S7_N,
                "P": S7_P,
                "rep": rep,
                "rep_complete": 0,
                "ok": 0,
                "error": str(exc)[:500],
                "sec": time.perf_counter() - started,
            }
            write_meta(rep_dir, row)
            rows.append(row)
        return rows


def collect_summary(raw_root: Path = RAW) -> pd.DataFrame:
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(raw_root.glob("*/*/*/rep*/meta.json"))]
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="S7 local monotonicity violations")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--R", type=int, default=S7_R, help="paired replications")
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", action="store_false", dest="resume")
    parser.add_argument("--smoke", action="store_true", help="run one paired replication")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)

    out = Path(args.out)
    raw_root = out / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)
    replications = 1 if args.smoke else int(args.R)
    jobs = [
        {"rep": rep, "raw_root": str(raw_root), "force_rerun": not args.resume}
        for rep in range(replications)
        if not args.resume or not _job_done(raw_root, rep)
    ]
    workers = worker_count(args.workers, default=1)
    print(f"[S7] paired_jobs={len(jobs)} conditions={len(S7_CONDITIONS)} workers={workers} out={out}", flush=True)
    if workers <= 1:
        for index, job in enumerate(jobs, start=1):
            rows = _worker(job)
            ok = sum(int(row.get("ok", 0)) for row in rows)
            print(f"[S7] {index}/{len(jobs)} rep={job['rep']} ok={ok}/{len(S7_CONDITIONS)}", flush=True)
    else:
        completed = 0
        for rows in run_parallel(jobs, _worker, max_workers=workers, desc="S7"):
            completed += 1
            ok = sum(int(row.get("ok", 0)) for row in rows)
            print(f"[S7] {completed}/{len(jobs)} ok={ok}/{len(S7_CONDITIONS)}", flush=True)

    recovery = collect_summary(raw_root)
    recovery.to_csv(out / "recovery_by_rep.csv", index=False)
    print(f"[S7] wrote {len(recovery)} rows to {out / 'recovery_by_rep.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
