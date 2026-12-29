"""Interaction / non-additive misspecification diagnostics for empirical units.

Models compared (full study)
----------------------------
- SCRM-r:       η = b + Aγ + Rθ
- SCRM-r_Int:   η = b + Aγ + Rθ + W·A·R·γθ
- SCRM-hf/hfr:  factorized P(s|γ)P(key|s,θ)
- SCRM-r_SoftMin (optional)

Subset study (``run_int_softmin_study``): SCRM-r vs Int vs SoftMin only.

Output: ``output/emp/scrm_r_factor_int/`` and ``output/emp/scrm_r_int_softmin/``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from analysis.diagnostics.load_units import load_unit
from analysis.protocol.metrics import corr, partial_corr
from analysis.protocol.role import role_table
from estimators.scrm_h.fit_f import fit_scrm_hf
from estimators.scrm_r.fit_ar import fit_scrm_r_ar
from estimators.scrm_r.fit_ar_int import fit_scrm_r_ar_int
from estimators.scrm_r.fit_ar_softmin import fit_scrm_r_ar_softmin
from paths import OUT_EMP, ensure_out_dirs
from sim.score_trad import state_to_sh


def _mf_row(unit: str, model: str, out: dict) -> dict:
    mf = out["modelfit"]
    row = {
        "unit": unit,
        "model": model,
        "LL": float(mf["LogLik"]),
        "neg2LL": float(mf.get("-2LL", -2.0 * mf["LogLik"])),
        "AIC": float(mf["AIC"]),
        "BIC": float(mf["BIC"]),
        "param_count": int(mf["param_count"]),
        "converged": bool(mf.get("converged", True)),
        "n_iter": int(mf.get("n_iter", mf.get("itertime", -1))),
        "stop_reason": str(mf.get("stop_reason", "")),
    }
    if "W_by_item" in out:
        W = np.asarray(out["W_by_item"], dtype=np.float64)
        row["mean_W"] = float(np.mean(W))
        row["mean_abs_W"] = float(np.mean(np.abs(W)))
        row["max_abs_W"] = float(np.max(np.abs(W))) if W.size else float("nan")
    return row


def _pack(label: str, out: dict) -> dict:
    return {
        "label": label,
        "gamma": np.asarray(out["theta_s"], dtype=np.float64),
        "theta": np.asarray(out["theta_h"], dtype=np.float64),
        "params": out.get("params"),
        "specs": out.get("specs"),
        "modelfit": dict(out["modelfit"]),
        "raw": out,
    }


def _obs_scores(ri, sd):
    s, h = state_to_sh(ri, sd)
    r = 2 * h - s
    return s.mean(1), h.mean(1), r.mean(1)


def _fair_role(unit: str, fits: dict, ri, sd) -> pd.DataFrame:
    sbar, hbar, rbar = _obs_scores(ri, sd)
    rows = []
    for name, f in fits.items():
        g = np.asarray(f["gamma"], float)
        t = np.asarray(f["theta"], float)
        if name == "SCRM-hf":
            cname, cbar = "hbar", hbar
        else:
            cname, cbar = "rbar", rbar
        rows.append(
            {
                "unit": unit,
                "model": name,
                "correct_index": cname,
                "r_g_sbar": corr(g, sbar),
                "r_t_c": corr(t, cbar),
                "r_t_sbar": corr(t, sbar),
                "r_t_c_given_g": partial_corr(t, cbar, g),
                "r_t_sbar_given_g": partial_corr(t, sbar, g),
                "r_g_sbar_given_t": partial_corr(g, sbar, t),
                "r_g_t": corr(g, t),
            }
        )
    return pd.DataFrame(rows)


def _latent_corr(fits: dict) -> pd.DataFrame:
    base_g = fits["SCRM-r"]["gamma"]
    base_t = fits["SCRM-r"]["theta"]
    rows = []
    for name, f in fits.items():
        g = f["gamma"]
        t = f["theta"]
        rows.append(
            {
                "model": name,
                "r_g_vs_SCRM-r": float(np.corrcoef(g, base_g)[0, 1]),
                "r_t_vs_SCRM-r": float(np.corrcoef(t, base_t)[0, 1]),
                "r_g_t": float(np.corrcoef(g, t)[0, 1]),
            }
        )
    return pd.DataFrame(rows)


def run_factor_int_unit(
    unit: str,
    out_dir: Path,
    *,
    skip_softmin: bool = False,
    verbose: bool = False,
) -> dict:
    """Full factorized / interaction compare for one empirical unit."""
    P, N, m, n, sd, ri = load_unit(unit)
    m, n, sd = list(m), list(n), list(sd)
    print(f"=== {unit}  P={P} N={N} ===", flush=True)

    print("fitting SCRM-r ...", flush=True)
    out_rar = fit_scrm_r_ar(P, N, m, n, sd, ri, verbose=verbose)
    ar_warm = {"params": out_rar["params"], "specs": out_rar["specs"]}

    print("fitting SCRM-r_Int ...", flush=True)
    out_int = fit_scrm_r_ar_int(P, N, m, n, sd, ri, verbose=verbose, ar_init=ar_warm)

    print("fitting SCRM-hf (key=h) ...", flush=True)
    out_f = fit_scrm_hf(P, N, m, n, sd, ri, key_mode="h", verbose=verbose)

    print("fitting SCRM-hfr (key=r) ...", flush=True)
    out_fr = fit_scrm_hf(P, N, m, n, sd, ri, key_mode="r", verbose=verbose)

    fits = {
        "SCRM-r": _pack("SCRM-r", out_rar),
        "SCRM-r_Int": _pack("SCRM-r_Int", out_int),
        "SCRM-hf": _pack("SCRM-hf", out_f),
        "SCRM-hfr": _pack("SCRM-hfr", out_fr),
    }
    mf_rows = [
        _mf_row(unit, "SCRM-r", out_rar),
        _mf_row(unit, "SCRM-r_Int", out_int),
        _mf_row(unit, "SCRM-hf", out_f),
        _mf_row(unit, "SCRM-hfr", out_fr),
    ]

    out_sm = None
    if not skip_softmin:
        print("fitting SCRM-r_SoftMin ...", flush=True)
        out_sm = fit_scrm_r_ar_softmin(P, N, m, n, sd, ri, verbose=verbose, ar_init=ar_warm)
        fits["SCRM-r_SoftMin"] = _pack("SCRM-r_SoftMin", out_sm)
        mf_rows.append(_mf_row(unit, "SCRM-r_SoftMin", out_sm))

    mf = pd.DataFrame(mf_rows)
    role_hist = role_table(fits, ri, sd, tag=unit)
    role_fair = _fair_role(unit, fits, ri, sd)
    lat = _latent_corr(fits)

    base_ll = float(out_rar["modelfit"]["LogLik"])
    base_bic = float(out_rar["modelfit"]["BIC"])
    delta = {}
    for name, out in [
        ("SCRM-r_Int", out_int),
        ("SCRM-hf", out_f),
        ("SCRM-hfr", out_fr),
    ]:
        delta[name] = {
            "delta_LL": float(out["modelfit"]["LogLik"] - base_ll),
            "delta_BIC": float(out["modelfit"]["BIC"] - base_bic),
        }
    if out_sm is not None:
        delta["SCRM-r_SoftMin"] = {
            "delta_LL": float(out_sm["modelfit"]["LogLik"] - base_ll),
            "delta_BIC": float(out_sm["modelfit"]["BIC"] - base_bic),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    mf.to_csv(out_dir / "modelfit.csv", index=False)
    role_hist.to_csv(out_dir / "role_hist_rbar.csv", index=False)
    role_fair.to_csv(out_dir / "role_fair.csv", index=False)
    lat.to_csv(out_dir / "latent_corr_vs_SCRM-r.csv", index=False)
    if "W_by_item" in out_int:
        pd.DataFrame({"unit": unit, "item": np.arange(1, N + 1), "W": out_int["W_by_item"]}).to_csv(
            out_dir / "W_by_item.csv", index=False
        )

    summary = {
        "unit": unit,
        "P": P,
        "N": N,
        "modelfit": mf.to_dict(orient="records"),
        "delta_vs_SCRM-r": delta,
        "role_fair": role_fair.to_dict(orient="records"),
        "latent_corr_vs_SCRM-r": lat.to_dict(orient="records"),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(mf.to_string(index=False), flush=True)
    return summary


def run_factor_int_study(
    units: Sequence[str] = ("Unit1", "Unit2"),
    *,
    out_dir: Path | None = None,
    skip_softmin: bool = False,
    verbose: bool = False,
) -> Path:
    """Run full interaction / factorized compare; write pooled CSVs."""
    ensure_out_dirs()
    root = Path(out_dir) if out_dir is not None else OUT_EMP / "scrm_r_factor_int"
    all_mf, all_fair, all_lat = [], [], []
    for unit in units:
        summary = run_factor_int_unit(
            unit, root / unit, skip_softmin=skip_softmin, verbose=verbose
        )
        all_mf.extend(summary["modelfit"])
        all_fair.extend(summary["role_fair"])
        for row in summary["latent_corr_vs_SCRM-r"]:
            all_lat.append({"unit": unit, **row})

    pd.DataFrame(all_mf).to_csv(root / "modelfit_all.csv", index=False)
    pd.DataFrame(all_fair).to_csv(root / "role_fair_all.csv", index=False)
    pd.DataFrame(all_lat).to_csv(root / "latent_corr_all.csv", index=False)

    deltas = []
    for unit in units:
        with open(root / unit / "summary.json", encoding="utf-8") as f:
            s = json.load(f)
        for model, d in s["delta_vs_SCRM-r"].items():
            deltas.append({"unit": unit, "model": model, **d})
    pd.DataFrame(deltas).to_csv(root / "delta_vs_SCRM-r.csv", index=False)
    print(f"\nWrote {root}", flush=True)
    return root


def run_int_softmin_unit(
    unit: str,
    out_dir: Path,
    *,
    skip_softmin: bool = False,
    verbose: bool = False,
) -> dict:
    """SCRM-r vs Int vs SoftMin for one unit."""
    P, N, m, n, sd, ri = load_unit(unit)
    print(f"=== {unit}  P={P} N={N} ===", flush=True)

    out_rar = fit_scrm_r_ar(P, N, m, n, sd, ri, verbose=verbose)
    ar_warm = {"params": out_rar["params"], "specs": out_rar["specs"]}
    out_int = fit_scrm_r_ar_int(P, N, m, n, sd, ri, verbose=verbose, ar_init=ar_warm)

    fits = {
        "SCRM-r": _pack("SCRM-r", out_rar),
        "SCRM-r_Int": _pack("SCRM-r_Int", out_int),
    }
    mf_rows = [_mf_row(unit, "SCRM-r", out_rar), _mf_row(unit, "SCRM-r_Int", out_int)]

    out_sm = None
    if not skip_softmin:
        out_sm = fit_scrm_r_ar_softmin(P, N, m, n, sd, ri, verbose=verbose, ar_init=ar_warm)
        fits["SCRM-r_SoftMin"] = _pack("SCRM-r_SoftMin", out_sm)
        mf_rows.append(_mf_row(unit, "SCRM-r_SoftMin", out_sm))

    mf = pd.DataFrame(mf_rows)
    role = role_table(fits, ri, sd, tag=unit)
    lat = _latent_corr(fits)

    out_dir.mkdir(parents=True, exist_ok=True)
    mf.to_csv(out_dir / "modelfit.csv", index=False)
    role.to_csv(out_dir / "role.csv", index=False)
    lat.to_csv(out_dir / "latent_corr_vs_SCRM-r.csv", index=False)
    pd.DataFrame({"unit": unit, "item": np.arange(1, N + 1), "W": out_int["W_by_item"]}).to_csv(
        out_dir / "W_by_item.csv", index=False
    )

    base_ll = float(out_rar["modelfit"]["LogLik"])
    base_bic = float(out_rar["modelfit"]["BIC"])
    delta = {
        "SCRM-r_Int": {
            "delta_LL": float(out_int["modelfit"]["LogLik"] - base_ll),
            "delta_BIC": float(out_int["modelfit"]["BIC"] - base_bic),
        }
    }
    if out_sm is not None:
        delta["SCRM-r_SoftMin"] = {
            "delta_LL": float(out_sm["modelfit"]["LogLik"] - base_ll),
            "delta_BIC": float(out_sm["modelfit"]["BIC"] - base_bic),
        }

    summary = {
        "unit": unit,
        "P": P,
        "N": N,
        "modelfit": mf.to_dict(orient="records"),
        "role": role.to_dict(orient="records"),
        "latent_corr_vs_SCRM-r": lat.to_dict(orient="records"),
        "delta_vs_SCRM-r": delta,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def run_int_softmin_study(
    units: Sequence[str] = ("Unit1", "Unit2"),
    *,
    out_dir: Path | None = None,
    skip_softmin: bool = False,
    verbose: bool = False,
) -> Path:
    ensure_out_dirs()
    root = Path(out_dir) if out_dir is not None else OUT_EMP / "scrm_r_int_softmin"
    all_mf, all_role = [], []
    for unit in units:
        summary = run_int_softmin_unit(
            unit, root / unit, skip_softmin=skip_softmin, verbose=verbose
        )
        all_mf.extend(summary["modelfit"])
        all_role.extend(summary["role"])

    pd.DataFrame(all_mf).to_csv(root / "modelfit_all.csv", index=False)
    pd.DataFrame(all_role).to_csv(root / "role_all.csv", index=False)
    print(f"\nWrote {root}", flush=True)
    return root


def main_factor_int(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SCRM-r vs Int vs SCRM-hf/SCRM-hfr empirical compare")
    ap.add_argument("--units", nargs="+", default=["Unit1", "Unit2"])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--skip-softmin", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)
    run_factor_int_study(
        args.units,
        out_dir=args.out,
        skip_softmin=args.skip_softmin,
        verbose=args.verbose,
    )
    return 0


def main_int_softmin(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SCRM-r Int / SoftMin empirical comparison")
    ap.add_argument("--units", nargs="+", default=["Unit1", "Unit2"])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--skip-softmin", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)
    run_int_softmin_study(
        args.units,
        out_dir=args.out,
        skip_softmin=args.skip_softmin,
        verbose=args.verbose,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main_factor_int())
