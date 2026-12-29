"""Re-summarize S1 from raw meta.json (+ .npy item metrics, no refit)."""
from __future__ import annotations

import argparse
from pathlib import Path

from paths import OUT_DIR, OUT_SIM, ensure_out_dirs
from sim.analyze.recovery_tables import cell_recovery_summary, write_convergence_tables, write_recovery_tables


def _default_raw() -> Path:
    for candidate in (OUT_SIM / "S1" / "raw", OUT_DIR / "output" / "sim" / "S1" / "raw"):
        if candidate.exists() and any(candidate.glob("**/meta.json")):
            return candidate
    return OUT_SIM / "S1" / "raw"


def _default_out() -> Path:
    return _default_raw().parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="S1 summary from raw")
    ap.add_argument("--raw", type=Path, default=None, help="S1 raw root (default: auto)")
    ap.add_argument("--out", type=Path, default=None, help="Output directory (default: auto)")
    ap.add_argument(
        "--no-recompute-item-metrics",
        action="store_true",
        help="Keep meta.json metrics only (skip .npy recompute)",
    )
    args = ap.parse_args(argv)

    ensure_out_dirs()
    raw_root = args.raw or _default_raw()
    out_dir = args.out or _default_out()

    recovery_path, item_path = write_recovery_tables(
        raw_root,
        out_dir,
        recovery_name="recovery.csv",
        item_name="item_params_by_rep.csv",
        recompute_item_metrics=not args.no_recompute_item_metrics,
    )

    import pandas as pd

    recovery = pd.read_csv(recovery_path)
    ok = recovery[recovery.ok == 1] if len(recovery) else recovery
    if len(ok):
        summary = cell_recovery_summary(ok, ["nm", "N", "P"])
        summary_path = out_dir / "recovery_summary.csv"
        summary.to_csv(summary_path, index=False)
        conv_by_rep, conv_summary = write_convergence_tables(ok, out_dir, group_keys=["nm", "N", "P"])
        msg = f"[S1 analyze] {len(ok)} ok → {recovery_path}"
        if item_path is not None:
            msg += f" + {item_path}"
        msg += f" + {summary_path}"
        print(msg, flush=True)
    else:
        print("[S1 analyze] no successful reps", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
