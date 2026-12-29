"""Test direct free-rho fitting on previously invalid S6 replications."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import homogeneous_design
from sim.common.s6_recovery_fit import _fit_m1_direct


def _load_true_params(rep_dir: Path, n_items: int) -> list[np.ndarray]:
    return [np.load(rep_dir / f"param_true_{item}.npy") for item in range(n_items)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--nm")
    parser.add_argument("--rho", type=float)
    parser.add_argument("--out", type=Path, default=Path("output/s6_direct_rho_test.csv"))
    args = parser.parse_args()

    candidates = []
    for meta_path in sorted(args.raw.glob("*/*/rep*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("nested_lrt_valid", 0)) == 1:
            continue
        if args.nm is not None and meta.get("nm") != args.nm:
            continue
        if args.rho is not None and float(meta.get("rho_true")) != args.rho:
            continue
        candidates.append((meta_path, meta))

    rows = []
    for meta_path, meta in candidates[: args.limit]:
        rep_dir = meta_path.parent
        n_items = int(meta["N"])
        m_design, n_design, state_design = homogeneous_design(n_items, int(meta["m"]), int(meta["n"]))
        response_index = np.load(rep_dir / "response_index.npy")
        true_gamma = np.load(rep_dir / "gamma_true.npy")
        true_theta = np.load(rep_dir / "theta_true.npy")
        true_params = _load_true_params(rep_dir, n_items)
        dummy_m0 = {
            "_raw_fit": {
                "params": [],
                "modelfit": {"converged": bool(meta.get("M0_converged", 0))},
                "technical": {},
            }
        }
        row_m0 = {"LogLik": float(meta["M0_LogLik"])}
        fit, row = _fit_m1_direct(
            int(meta["P"]),
            m_design,
            n_design,
            state_design,
            response_index,
            true_gamma,
            true_theta,
            true_params,
            dummy_m0,
            row_m0,
            max_attempts=1,
        )
        technical = fit["technical"]
        raw_fit = fit["_raw_fit"]
        coarse_path = technical.get("cov_list_coarse", [])
        fine_path = technical.get("cov_list_fine", [])
        fine_item_change = technical.get("item_change_list_fine", [])
        fine_rho_change = technical.get("rho_change_list_fine", [])
        rows.append(
            {
                "nm": meta["nm"],
                "rho_true": float(meta["rho_true"]),
                "rep": int(meta["rep"]),
                "old_stop_reason": meta.get("M1_stop_reason"),
                "old_last_param_change": meta.get("M1_last_param_change"),
                "new_converged": int(row.get("converged", 0)),
                "new_fit_valid": int(row.get("fit_valid", 0)),
                "new_stop_reason": row.get("stop_reason"),
                "new_n_iter": int(row.get("n_iter", 0)),
                "new_n_iter_coarse": int(technical.get("itertime_coarse", 0)),
                "new_n_iter_fine": int(technical.get("itertime_fine", 0)),
                "new_coarse_converged": int(technical.get("coarse_converged", 0)),
                "new_coarse_stop_reason": technical.get("coarse_stop_reason"),
                "new_last_param_change": row.get("last_param_change"),
                "new_raw_LogLik": raw_fit["modelfit"].get("LogLik"),
                "M0_LogLik": meta.get("M0_LogLik"),
                "new_rho_hat": row.get("rho_hat"),
                "rho_after_first_coarse_em": coarse_path[0] if coarse_path else np.nan,
                "rho_after_coarse": technical.get("cov_after_coarse"),
                "rho_fine_first": fine_path[0] if fine_path else np.nan,
                "last_item_param_change": fine_item_change[-1] if fine_item_change else np.nan,
                "last_rho_change": fine_rho_change[-1] if fine_rho_change else np.nan,
                "m1_use_m0_params": row.get("m1_use_m0_params"),
            }
        )
        print(pd.DataFrame(rows[-1:]).to_string(index=False), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"Wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
