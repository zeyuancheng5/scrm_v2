"""
Re-summarize refit_strict results and compare with original recovery tables.

  python -m sim.analyze.refit_compare --study S1
  python -m sim.analyze.refit_compare --study S2
  python -m sim.analyze.refit_compare --study S1 --include-rescue
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from paths import OUT_SIM, ensure_out_dirs
from sim.analyze.recovery_tables import cell_recovery_summary, write_convergence_tables
from sim.common.refit_strict import (
    REFIT_PROTOCOL,
    REFIT_SUBDIR,
    RESCUE_SUBDIR,
    _normalize_gen_meta,
)

STUDY_CFG = {
    "S1": {
        "root": OUT_SIM / "S1",
        "recovery_name": "recovery.csv",
        "group_keys": ["nm", "N", "P"],
    },
    "S2": {
        "root": OUT_SIM / "S2",
        "recovery_name": "recovery_by_layer.csv",
        "group_keys": ["nm", "layer"],
    },
}


def _collect_refit_rows(raw_root: Path, *, subdir: str) -> list[dict]:
    rows: list[dict] = []
    for mp in sorted(raw_root.glob(f"**/{subdir}/meta.json")):
        rep_dir = mp.parent.parent
        base = _normalize_gen_meta(
            rep_dir,
            json.loads((rep_dir / "meta.json").read_text(encoding="utf-8")),
        )
        refit = json.loads(mp.read_text(encoding="utf-8"))
        if str(refit.get("refit_protocol", "")) != REFIT_PROTOCOL:
            continue
        row = {**base, **{f"orig_{k}": v for k, v in base.items()}}
        for k, v in refit.items():
            if k in {"rescue_attempts"}:
                continue
            row[k] = v
        row["rep_dir"] = str(rep_dir)
        row["refit_source"] = subdir
        rows.append(row)
    return rows


def _metric_delta_table(
    before: pd.DataFrame,
    after: pd.DataFrame,
    keys: Iterable[str],
    metrics: Iterable[str],
) -> pd.DataFrame:
    keys = [k for k in keys if k in before.columns and k in after.columns]
    metrics = [m for m in metrics if m in before.columns and m in after.columns]
    if not keys or not metrics:
        return pd.DataFrame()
    b = before.groupby(keys, as_index=False)[metrics].mean()
    a = after.groupby(keys, as_index=False)[metrics].mean()
    merged = b.merge(a, on=keys, suffixes=("_orig", "_refit"))
    for m in metrics:
        merged[f"delta_{m}"] = merged[f"{m}_refit"] - merged[f"{m}_orig"]
    return merged


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Compare original vs refit_strict recovery")
    ap.add_argument("--study", choices=("S1", "S2"), required=True)
    ap.add_argument("--raw", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument(
        "--include-rescue",
        action="store_true",
        help="also write rescue-based tables (refit_rescue/)",
    )
    ap.add_argument(
        "--metrics-on",
        choices=("converged", "all"),
        default="converged",
        help="recovery metrics: only refit_converged=1 or all ok reps",
    )
    args = ap.parse_args(argv)

    ensure_out_dirs()
    cfg = STUDY_CFG[args.study]
    study_root = Path(args.out or cfg["root"])
    raw_root = Path(args.raw or study_root / "raw")
    out_dir = study_root / "refit_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    orig_path = study_root / cfg["recovery_name"]
    if not orig_path.is_file():
        print(f"[{args.study} refit compare] missing {orig_path}; run study runner first", flush=True)
        return 1
    orig = pd.read_csv(orig_path)
    orig_ok = orig[orig.ok == 1] if "ok" in orig.columns else orig

    for subdir, tag in ((REFIT_SUBDIR, "strict"), (RESCUE_SUBDIR, "rescue")):
        if subdir == RESCUE_SUBDIR and not args.include_rescue:
            continue
        rows = _collect_refit_rows(raw_root, subdir=subdir)
        if not rows:
            print(f"[{args.study} refit compare] no {subdir} results", flush=True)
            continue

        refit = pd.DataFrame(rows)
        if "refit_converged" in refit.columns:
            refit = refit.copy()
            refit["converged"] = refit["refit_converged"].astype(int)
        by_rep_path = out_dir / f"recovery_{tag}_by_rep.csv"
        refit.to_csv(by_rep_path, index=False)

        group_keys = cfg["group_keys"]
        use = refit[refit.refit_converged == 1] if args.metrics_on == "converged" and "refit_converged" in refit.columns else refit

        summary = cell_recovery_summary(use, group_keys) if len(use) else pd.DataFrame()
        summary_path = out_dir / f"recovery_{tag}_summary.csv"
        if len(summary):
            summary.to_csv(summary_path, index=False)

        conv_by_rep, conv_summary_path = write_convergence_tables(refit, out_dir, group_keys=group_keys)
        if conv_summary_path is not None:
            conv_tag_path = out_dir / f"convergence_{tag}_summary.csv"
            if conv_summary_path != conv_tag_path and conv_summary_path.exists():
                conv_summary_path.rename(conv_tag_path)

        # Per-cell convergence accounting (attempted vs converged vs failed)
        acc_rows = []
        for keys, g in refit.groupby([k for k in group_keys if k in refit.columns]):
            if not isinstance(keys, tuple):
                keys = (keys,)
            rec = dict(zip(group_keys, keys))
            rec["n_attempted"] = len(g)
            rec["n_converged"] = int(g.get("refit_converged", g.get("converged", 0)).astype(int).sum())
            rec["converged_rate"] = rec["n_converged"] / rec["n_attempted"] if rec["n_attempted"] else float("nan")
            rec["n_failed"] = rec["n_attempted"] - rec["n_converged"]
            if "refit_status" in g.columns:
                for status, cnt in g["refit_status"].value_counts().items():
                    rec[f"n_{status}"] = int(cnt)
            acc_rows.append(rec)
        acc = pd.DataFrame(acc_rows)
        acc_path = out_dir / f"fit_accounting_{tag}.csv"
        acc.to_csv(acc_path, index=False)

        metrics = [c for c in ("b_rmse", "r_g", "r_t", "A_rmse", "R_rmse") if c in orig_ok.columns]
        if metrics and len(use):
            # merge on rep keys
            merge_keys = [k for k in ("nm", "N", "P", "layer", "rep") if k in orig_ok.columns and k in use.columns]
            if merge_keys:
                b_rep = orig_ok[merge_keys + metrics].rename(columns={m: f"{m}_orig" for m in metrics})
                a_rep = use[merge_keys + [m for m in metrics if m in use.columns]].rename(
                    columns={m: f"{m}_refit" for m in metrics if m in use.columns}
                )
                paired = b_rep.merge(a_rep, on=merge_keys, how="inner")
                for m in metrics:
                    if f"{m}_orig" in paired.columns and f"{m}_refit" in paired.columns:
                        paired[f"delta_{m}"] = paired[f"{m}_refit"] - paired[f"{m}_orig"]
                paired_path = out_dir / f"rep_delta_{tag}.csv"
                paired.to_csv(paired_path, index=False)

                cell_delta = _metric_delta_table(orig_ok, use, group_keys, metrics)
                cell_delta_path = out_dir / f"cell_delta_{tag}.csv"
                cell_delta.to_csv(cell_delta_path, index=False)
                print(
                    f"[{args.study} refit/{tag}] recovery n={len(use)}/{len(refit)} "
                    f"converged={int(refit['refit_converged'].sum())}/{len(refit)} → "
                    f"{summary_path} + {acc_path} + {cell_delta_path}",
                    flush=True,
                )
            else:
                print(f"[{args.study} refit/{tag}] → {summary_path} + {acc_path}", flush=True)
        else:
            print(f"[{args.study} refit/{tag}] → {summary_path} + {acc_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
