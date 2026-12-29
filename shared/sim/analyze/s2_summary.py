"""Re-summarize S2 from raw meta.json (+ .npy item metrics, no refit)."""
from __future__ import annotations

import argparse
from pathlib import Path

from paths import OUT_DIR, OUT_SIM, ensure_out_dirs
from sim.analyze.recovery_tables import cell_recovery_summary, write_convergence_tables, write_recovery_tables


def _default_raw() -> Path:
    for candidate in (OUT_SIM / "S2" / "raw", OUT_DIR / "output" / "sim" / "S2" / "raw"):
        if candidate.exists() and any(candidate.glob("**/meta.json")):
            return candidate
    return OUT_SIM / "S2" / "raw"


def _default_out() -> Path:
    return _default_raw().parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="S2 summary from raw")
    ap.add_argument("--raw", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-recompute-item-metrics", action="store_true")
    args = ap.parse_args(argv)

    ensure_out_dirs()
    raw_root = args.raw or _default_raw()
    out_dir = args.out or _default_out()

    recovery_path, item_path = write_recovery_tables(
        raw_root,
        out_dir,
        recovery_name="recovery_by_layer.csv",
        item_name="item_params_by_rep.csv",
        recompute_item_metrics=not args.no_recompute_item_metrics,
    )

    import pandas as pd

    recovery = pd.read_csv(recovery_path)
    completed = recovery[recovery.ok == 1] if len(recovery) else recovery
    if len(completed) and "layer" in completed.columns:
        summary = cell_recovery_summary(completed, ["nm", "layer"])
        summary_path = out_dir / "recovery_by_layer_summary.csv"
        summary.to_csv(summary_path, index=False)
        conv_by_rep, conv_summary = write_convergence_tables(
            completed, out_dir, group_keys=["nm", "layer"]
        )
        msg = f"[S2 analyze] {len(completed)} completed → {recovery_path}"
        if item_path is not None:
            msg += f" + {item_path}"
        msg += f" + {summary_path}"
        print(msg, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
