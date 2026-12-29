"""Stack Fisher metrics (I, SE, κ_I, det) across emp + S4 + S3plus."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import EMP_UNITS
from paths import OUT_EMP, OUT_SIM, ROOT, ensure_out_dirs, ensure_repo_on_path
from analysis.fisher.metrics import FISHER_CORE_COLUMNS, normalize_fisher_columns, select_fisher_view

ensure_repo_on_path()

from sim.channel_plus.layout import RAW as S3_RAW  # noqa: E402


def _emp_unit_dirs(base: Path) -> list[Path]:
    """Only Unit1/Unit2 protocol dirs — ignore stray Unit*.log files."""
    out: list[Path] = []
    for name in EMP_UNITS:
        d = base / name
        if d.is_dir():
            out.append(d)
    return out


def _emp_needs_refresh(base: Path) -> bool:
    for unit_dir in _emp_unit_dirs(base):
        p = unit_dir / "info_se.csv"
        if not p.exists():
            return True
        df = pd.read_csv(p)
        sub = df[df["model"].isin(["SCRM-r", "SCRM-h"])]
        if sub.empty:
            return True
        if "mean_I_gg" not in sub.columns:
            return True
        if sub["mean_I_gg"].isna().all():
            return True
    return False


def refresh_emp_fisher(base: Path = OUT_EMP) -> None:
    """Refit SCRM-r/h per Unit and rewrite info_se.csv with full Fisher columns."""
    from analysis.diagnostics.load_units import load_unit
    from analysis.protocol.fit_suite import fit_named
    from analysis.fisher.info_se import info_se_table

    base = Path(base)
    for unit_dir in _emp_unit_dirs(base):
        unit = unit_dir.name
        P, N, m, n, sd, ri = load_unit(unit)
        fits = {}
        for name in ("SCRM-r", "SCRM-h"):
            fits[name] = fit_named(
                name,
                P=P,
                N=N,
                m_design=list(m),
                n_design=list(n),
                state_design=list(sd),
                response_index=ri,
                m=int(m[0]),
                n=int(n[0]),
                work_dir=None,
                verbose=False,
            )
        info = info_se_table(fits, response_index=ri, tag=unit, compute_psd=False)
        path = unit_dir / "info_se.csv"
        if path.exists():
            old = pd.read_csv(path)
            keep = old[~old["model"].isin(info["model"])]
            info = pd.concat([keep, info], ignore_index=True)
        info.to_csv(path, index=False)
        print(f"[fisher_metrics] refreshed {path}", flush=True)


def _resolve_s4_path(path: Path) -> Path:
    path = Path(path)
    if (path / "info_se_all.csv").is_file():
        return path
    alt = ROOT / "output" / "output" / "sim" / "S4"
    if (alt / "info_se_all.csv").is_file():
        return alt
    return path


def _load_emp(base: Path) -> pd.DataFrame:
    rows = []
    for unit_dir in _emp_unit_dirs(base):
        p = unit_dir / "info_se.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df = normalize_fisher_columns(df)
        sub = df[df["model"].isin(["SCRM-r", "SCRM-h"])].copy()
        sub["study"] = "emp"
        sub["source"] = "empirical"
        sub["unit"] = unit_dir.name
        if "tag" in sub.columns:
            sub["tag"] = sub["tag"].fillna(unit_dir.name)
        else:
            sub["tag"] = unit_dir.name
        rows.append(sub)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _load_s4(path: Path) -> pd.DataFrame:
    path = _resolve_s4_path(path)
    p = path / "info_se_all.csv"
    if not p.is_file():
        print(f"[fisher_metrics] S4 not found at {path} (skip)", flush=True)
        return pd.DataFrame()
    df = pd.read_csv(p)
    df = normalize_fisher_columns(df)
    sub = df[df["model"].isin(["SCRM-r", "SCRM-h"])].copy()
    sub["study"] = "S4"
    sub["source"] = "simulation"
    sub["dgp"] = "SCRM-r"
    return sub


def _load_s3plus(raw: Path) -> pd.DataFrame:
    rows = []
    for mp in sorted(raw.glob("**/meta.json")):
        if mp.parent.name == "protocol":
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if meta.get("ok") != 1:
            continue
        has_new = "info_r_kappa_I" in meta
        has_legacy = "info_r_mean_abs_corr_I_gt" in meta
        if not has_new and not has_legacy:
            continue
        for model, prefix in (("SCRM-r", "info_r_"), ("SCRM-h", "info_a_")):
            row = {
                "study": "S3plus",
                "source": "simulation",
                "tag": (
                    f"S3plus_{meta.get('nm')}_ks{meta.get('kappa_s')}"
                    f"_kr{meta.get('kappa_r')}_r{meta.get('rep')}"
                ),
                "nm": meta.get("nm"),
                "kappa_s": meta.get("kappa_s"),
                "kappa_r": meta.get("kappa_r"),
                "rep": meta.get("rep"),
                "model": model,
                "dgp": meta.get("dgp", "SCRM-r_empcal"),
            }
            for col in FISHER_CORE_COLUMNS:
                key = f"{prefix}{col}"
                if key in meta:
                    row[col] = meta[key]
                elif col == "kappa_I" and f"{prefix}mean_abs_corr_I_gt" in meta:
                    row[col] = meta[f"{prefix}mean_abs_corr_I_gt"]
                elif col == "mean_I_gt" and f"{prefix}mean_abs_I_gt" in meta:
                    row[col] = meta[f"{prefix}mean_abs_I_gt"]
                elif col == "se_theta" and f"{prefix}mean_se_theta_given_gamma" in meta:
                    row[col] = meta[f"{prefix}mean_se_theta_given_gamma"]
                elif col == "se_gamma" and f"{prefix}mean_se_gamma_given_theta" in meta:
                    row[col] = meta[f"{prefix}mean_se_gamma_given_theta"]
                elif col == "I_theta_joint" and f"{prefix}mean_I_theta_given_gamma" in meta:
                    row[col] = meta[f"{prefix}mean_I_theta_given_gamma"]
                elif col == "I_gamma_joint" and f"{prefix}mean_I_gamma_given_theta" in meta:
                    row[col] = meta[f"{prefix}mean_I_gamma_given_gamma"]
                elif col == "mean_log_det" and f"{prefix}mean_log_det" in meta:
                    row[col] = meta[f"{prefix}mean_log_det"]
            if "mean_det" not in row and "mean_log_det" in row:
                row["mean_det"] = float(np.exp(row["mean_log_det"]))
            if model == "SCRM-r" and "info_r_fisher_error" in meta:
                row["fisher_se_error"] = meta["info_r_fisher_error"]
            if model == "SCRM-h" and "info_a_fisher_error" in meta:
                row["fisher_se_error"] = meta["info_a_fisher_error"]
            rows.append(row)
    return pd.DataFrame(rows)


def _aggregate_s3(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    keys = ["study", "nm", "kappa_s", "kappa_r", "model"]
    agg = {c: (c, "mean") for c in FISHER_CORE_COLUMNS if c in df.columns}
    agg["n_rep"] = ("rep", "count")
    out = df.groupby(keys, dropna=False).agg(**agg).reset_index()
    out["source"] = "simulation_agg"
    return out


def _aggregate_s4(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "nm" not in df.columns:
        return pd.DataFrame()
    keys = ["study", "nm", "model"]
    agg = {c: (c, "mean") for c in FISHER_CORE_COLUMNS if c in df.columns}
    agg["n_rep"] = ("rep", "count")
    out = df.groupby(keys, dropna=False).agg(**agg).reset_index()
    out["source"] = "simulation_agg"
    out["dgp"] = "SCRM-r"
    return out


def _aggregate_emp(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    keys = ["study", "unit", "model"]
    keys = [k for k in keys if k in df.columns]
    metric_cols = [c for c in FISHER_CORE_COLUMNS if c in df.columns]
    if not keys or not metric_cols:
        return df
    out = df.groupby(keys, dropna=False)[metric_cols].mean().reset_index()
    out["source"] = "empirical"
    return out


def _print_preview(compact: pd.DataFrame) -> None:
    for study, g in compact.groupby("study", dropna=False):
        view = select_fisher_view(g)
        print(f"\n--- {study} (n={len(view)}) ---", flush=True)
        print(view.head(6).to_string(index=False), flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Unified Fisher metrics table (emp + sim)")
    ap.add_argument("--out", type=Path, default=OUT_SIM / "fisher_metrics")
    ap.add_argument("--emp", type=Path, default=OUT_EMP)
    ap.add_argument("--s4", type=Path, default=OUT_SIM / "S4")
    ap.add_argument("--s3-raw", type=Path, default=S3_RAW)
    ap.add_argument(
        "--refresh-emp",
        action="store_true",
        help="refit SCRM-r/h on Unit1/2 and rewrite info_se.csv (fills mean_I_gg etc.)",
    )
    ap.add_argument(
        "--no-auto-refresh-emp",
        action="store_true",
        help="do not auto-refresh emp when mean_I_gg is missing",
    )
    args = ap.parse_args(argv)

    ensure_out_dirs()
    emp_base = Path(args.emp)
    if args.refresh_emp or (
        not args.no_auto_refresh_emp and _emp_needs_refresh(emp_base)
    ):
        print("[fisher_metrics] refreshing empirical Fisher columns …", flush=True)
        refresh_emp_fisher(emp_base)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    emp = _load_emp(emp_base)
    s4 = _load_s4(Path(args.s4))
    s3 = _load_s3plus(Path(args.s3_raw))

    parts = [df for df in (emp, s4, s3) if len(df)]
    if not parts:
        print("[fisher_metrics] no inputs found", flush=True)
        return 1

    all_df = pd.concat(parts, ignore_index=True, sort=False)
    all_df = normalize_fisher_columns(all_df)
    all_df.to_csv(out / "fisher_metrics_all.csv", index=False)

    compact = select_fisher_view(all_df)
    compact.to_csv(out / "fisher_metrics_compact.csv", index=False)

    if len(s4):
        _aggregate_s4(s4).to_csv(out / "fisher_metrics_S4_by_nm.csv", index=False)
    if len(s3):
        _aggregate_s3(s3).to_csv(out / "fisher_metrics_S3plus_by_cell.csv", index=False)
    if len(emp):
        _aggregate_emp(emp).to_csv(out / "fisher_metrics_emp.csv", index=False)

    print(f"[fisher_metrics] rows={len(all_df)} → {out/'fisher_metrics_all.csv'}", flush=True)
    counts = all_df.groupby("study").size().to_dict()
    print(f"[fisher_metrics] by study: {counts}", flush=True)
    _print_preview(compact)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
