"""
Audit S1/S2 readiness for strict continue-refit (no EM, no data generation).

  # 仅检查磁盘状态（轻量）
  python -m sim.check_s1_s2_refit
  python -m sim.check_s1_s2_refit --study S1
  python -m sim.check_s1_s2_refit --study S2 --verbose

  # 续估 + 对比（需你明确执行，见下方命令）
  python -m sim.run_study_refit_strict --study S1 --workers 8
  python -m sim.run_study_refit_strict --study S2 --workers 8
  python -m sim.analyze.refit_compare --study S1
  python -m sim.analyze.refit_compare --study S2
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

from paths import OUT_SIM, ensure_repo_on_path

ensure_repo_on_path()

from sim.common.fit_convergence import meta_has_recovery_fit_record  # noqa: E402
from sim.common.refit_strict import (  # noqa: E402
    REFIT_SUBDIR,
    _normalize_gen_meta,
    rep_has_original_fit,
    rep_refit_done,
)

STUDY_ROOTS = {
    "S1": OUT_SIM / "S1",
    "S2": OUT_SIM / "S2",
}

S1_GROUP = ("nm", "N", "P")
S2_GROUP = ("nm", "layer")


def _iter_rep_dirs(raw_root: Path) -> Iterable[Path]:
    for mp in sorted(raw_root.glob("**/meta.json")):
        rep = mp.parent
        if rep.name in {REFIT_SUBDIR, "refit_rescue", "fit"}:
            continue
        yield rep


def _cell_key(meta: dict, group: tuple[str, ...]) -> tuple:
    return tuple(meta.get(k, "") for k in group)


def audit_study(study: str, *, verbose: bool = False) -> Dict[str, Any]:
    root = STUDY_ROOTS[study]
    raw = root / "raw"
    group = S1_GROUP if study == "S1" else S2_GROUP

    counts = Counter()
    refit_status = Counter()
    orig_conv = Counter()
    cell_total: dict[tuple, int] = defaultdict(int)
    cell_orig_ok: dict[tuple, int] = defaultdict(int)
    cell_refit_done: dict[tuple, int] = defaultdict(int)
    cell_refit_conv: dict[tuple, int] = defaultdict(int)
    issues: List[str] = []

    if not raw.is_dir():
        return {"study": study, "error": f"missing raw root: {raw}"}

    for rep in _iter_rep_dirs(raw):
        counts["rep_dirs"] += 1
        meta_path = rep / "meta.json"
        try:
            meta = _normalize_gen_meta(
                rep,
                json.loads(meta_path.read_text(encoding="utf-8")),
            )
        except Exception as exc:  # noqa: BLE001
            counts["meta_read_fail"] += 1
            issues.append(f"{rep}: meta read fail ({exc})")
            continue

        cell = _cell_key(meta, group)
        cell_total[cell] += 1

        if int(meta.get("ok", 0)) != 1:
            counts["orig_not_ok"] += 1
            if verbose:
                issues.append(f"{rep}: ok=0")
            continue

        counts["orig_ok"] += 1
        cell_orig_ok[cell] += 1

        if not rep_has_original_fit(rep):
            counts["orig_missing_hat"] += 1
            issues.append(f"{rep}: missing param_hat or response_index")
            continue

        counts["orig_fit_ready"] += 1

        if meta_has_recovery_fit_record(meta, rep):
            counts["orig_has_conv_record"] += 1
            orig_conv["recorded"] += 1
        else:
            counts["orig_legacy_no_conv"] += 1
            orig_conv["legacy"] += 1

        refit_meta_path = rep / REFIT_SUBDIR / "meta.json"
        if not refit_meta_path.is_file():
            counts["refit_pending"] += 1
            continue
        if not rep_refit_done(rep):
            counts["refit_stale"] += 1
            counts["refit_pending"] += 1
            continue

        counts["refit_done"] += 1
        cell_refit_done[cell] += 1
        refit = json.loads(refit_meta_path.read_text(encoding="utf-8"))
        status = str(refit.get("refit_status", refit.get("stop_reason", "unknown")))
        refit_status[status] += 1
        if int(refit.get("refit_converged", refit.get("converged", 0))) == 1:
            counts["refit_converged"] += 1
            cell_refit_conv[cell] += 1
        else:
            counts["refit_failed"] += 1

    summary = {
        "study": study,
        "raw_root": str(raw),
        "counts": dict(counts),
        "orig_conv_breakdown": dict(orig_conv),
        "refit_status_breakdown": dict(refit_status),
        "n_cells": len(cell_total),
        "n_issues": len(issues),
    }

    # per-cell table (compact)
    rows = []
    for cell in sorted(cell_total.keys()):
        n = cell_total[cell]
        n_ok = cell_orig_ok[cell]
        n_ready = min(n_ok, n)  # approx; detailed below
        n_refit = cell_refit_done[cell]
        n_conv = cell_refit_conv[cell]
        rows.append(
            {
                **dict(zip(group, cell)),
                "n_rep": n,
                "n_orig_ok": n_ok,
                "n_refit_done": n_refit,
                "n_refit_converged": n_conv,
                "refit_converged_rate": (n_conv / n_refit) if n_refit else None,
                "refit_pending": max(n_ok - n_refit, 0),
            }
        )
    summary["by_cell"] = rows

    if verbose and issues:
        summary["issues_sample"] = issues[:50]

    return summary


def _print_summary(rep: Dict[str, Any]) -> None:
    study = rep["study"]
    if "error" in rep:
        print(f"[{study}] ERROR: {rep['error']}")
        return

    c = rep["counts"]
    print(f"\n=== {study} audit ===")
    print(f"raw: {rep['raw_root']}")
    print(
        f"  rep_dirs={c.get('rep_dirs', 0)}  "
        f"orig_ok={c.get('orig_ok', 0)}  "
        f"fit_ready={c.get('orig_fit_ready', 0)}  "
        f"legacy_no_conv={c.get('orig_legacy_no_conv', 0)}"
    )
    print(
        f"  refit_done={c.get('refit_done', 0)}  "
        f"refit_converged={c.get('refit_converged', 0)}  "
        f"refit_failed={c.get('refit_failed', 0)}  "
        f"refit_stale={c.get('refit_stale', 0)}  "
        f"refit_pending={c.get('refit_pending', 0)}"
    )
    if rep.get("refit_status_breakdown"):
        print(f"  refit_status: {rep['refit_status_breakdown']}")
    if rep.get("orig_conv_breakdown"):
        print(f"  orig_conv_record: {rep['orig_conv_breakdown']}")

    pending_cells = [r for r in rep["by_cell"] if (r.get("refit_pending") or 0) > 0]
    if pending_cells:
        print(f"  cells with pending refit: {len(pending_cells)} / {rep['n_cells']}")
        for r in pending_cells[:8]:
            keys = " ".join(f"{k}={r[k]}" for k in r if k.startswith("n_") or k in ("nm", "N", "P", "layer"))
            print(f"    {keys}")
        if len(pending_cells) > 8:
            print(f"    ... +{len(pending_cells) - 8} more")

    if rep.get("n_issues"):
        print(f"  issues: {rep['n_issues']} (use --verbose for sample)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Audit S1/S2 refit readiness (no EM)")
    ap.add_argument("--study", choices=("S1", "S2", "both"), default="both")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--json", type=Path, default=None, help="write full audit JSON")
    args = ap.parse_args(argv)

    studies = ["S1", "S2"] if args.study == "both" else [args.study]
    reports = [audit_study(s, verbose=args.verbose) for s in studies]
    for rep in reports:
        _print_summary(rep)

    if args.json:
        import json as _json

        payload = reports[0] if len(reports) == 1 else reports
        args.json.write_text(_json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n→ {args.json}")

    print(
        "\n[执行续估]\n"
        "  python -m sim.run_study_refit_strict --study S1 --workers 8\n"
        "  python -m sim.run_study_refit_strict --study S2 --workers 8\n"
        "[重分析对比]\n"
        "  python -m sim.analyze.refit_compare --study S1\n"
        "  python -m sim.analyze.refit_compare --study S2"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
