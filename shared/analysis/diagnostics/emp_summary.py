"""
Empirical analysis summary: IC comparison, SCRM-r item params, latent role, SE.

  python -m emp.analyze_emp_summary
  python -m emp.analyze_emp_summary --run   # fit + analyze
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from config import DEFAULT_MODELS, EMP_UNITS
from paths import OUT_EMP, ensure_out_dirs, ensure_repo_on_path

ensure_repo_on_path()

from analysis.diagnostics.load_units import load_unit  # noqa: E402
from analysis.protocol.metrics import corr, partial_corr  # noqa: E402
from analysis.fisher.info_se import l_series_info_compare  # noqa: E402
from analysis.protocol.pipeline import run_protocol  # noqa: E402
from analysis.protocol.fit_suite import fit_named  # noqa: E402
from analysis.protocol.preference_leak import preference_leak_summary, preference_leak_table  # noqa: E402
from sim.score_trad import person_mean_s_r  # noqa: E402


def _load_unit_dir(unit: str, base: Path) -> Dict:
    d = base / unit
    out = {"unit": unit, "dir": d}
    for name in (
        "fit_ic",
        "role",
        "disentangle",
        "info_se",
        "scrm_r_item_params",
        "l_series_info_compare",
        "sparse",
        "meta",
    ):
        p = d / f"{name}.csv" if name != "meta" else d / "meta.json"
        if name == "meta":
            out[name] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        elif p.exists():
            out[name] = pd.read_csv(p)
        else:
            out[name] = pd.DataFrame() if name != "meta" else {}
    return out


def _ic_winners(ic: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for crit in ("neg2LL", "AIC", "BIC", "CAIC"):
        if crit not in ic.columns:
            continue
        w = ic.loc[ic[crit].idxmin(), "model"]
        rows.append({"criterion": crit, "winner": w, "value": float(ic[crit].min())})
    return pd.DataFrame(rows)


def _one_d_role_extension(
    fits: Dict,
    response_index: np.ndarray,
    state_design,
    scrm_r_label: str = "SCRM-r",
) -> pd.DataFrame:
    """Full preference-leak table (SCRM-r γ/θ + 1D models)."""
    return preference_leak_table(
        fits, response_index, state_design, scrm_r_label=scrm_r_label
    )


def analyze_unit(unit: str, base: Path = OUT_EMP) -> Dict[str, pd.DataFrame]:
    data = _load_unit_dir(unit, base)
    ic = data["fit_ic"]
    role = data["role"]
    dis = data["disentangle"]
    se = data["info_se"]
    items = data["scrm_r_item_params"]

    tables: Dict[str, pd.DataFrame] = {}
    if len(ic):
        ic2 = ic.copy()
        ic2["unit"] = unit
        tables["fit_ic"] = ic2
        tables["ic_winners"] = _ic_winners(ic)

    if len(role):
        role2 = role.copy()
        role2["unit"] = unit
        tables["role_2d"] = role2

    if len(dis):
        dis2 = dis.copy()
        dis2["unit"] = unit
        tables["disentangle_1d"] = dis2

    if len(items):
        items2 = items.copy()
        items2["unit"] = unit
        tables["scrm_r_item_params"] = items2

    if len(se):
        se2 = se.copy()
        se2["unit"] = unit
        tables["info_se"] = se2

    lcmp = data["l_series_info_compare"]
    if len(lcmp):
        lcmp2 = lcmp.copy()
        lcmp2["unit"] = unit
        tables["l_series_info_compare"] = lcmp2

    return tables


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Empirical analysis summary")
    ap.add_argument("--units", nargs="+", default=["Unit1", "Unit2"])
    ap.add_argument("--out", type=Path, default=OUT_EMP)
    ap.add_argument("--run", action="store_true", help="Run full protocol before analyze")
    ap.add_argument(
        "--l-info-only",
        action="store_true",
        help="Refit only SCRM-h+SCRM-r and refresh Fisher SE / L-series compare tables",
    )
    ap.add_argument(
        "--pref-leak-only",
        action="store_true",
        help="Refit all models and refresh preference-leak / role_1d_ext tables",
    )
    ap.add_argument("--skip-mirt", action="store_true")
    args = ap.parse_args(argv)

    ensure_out_dirs()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    one_d_roles: List[pd.DataFrame] = []
    pref_summaries: List[pd.DataFrame] = []
    l_series_tables: List[pd.DataFrame] = []

    if args.pref_leak_only:
        for u in args.units:
            tag = u if u in EMP_UNITS else u
            P, N, m, n, sd, ri = load_unit(u)
            res = run_protocol(
                ri, m, n, sd, tag=tag, out_dir=out / tag, skip_mirt=args.skip_mirt
            )
            ext = _one_d_role_extension(res["fits"], ri, sd)
            if len(ext):
                ext["unit"] = tag
                one_d_roles.append(ext)
                summ = preference_leak_summary(ext)
                if len(summ):
                    summ["unit"] = tag
                    pref_summaries.append(summ)
            print(f"[emp] {tag} preference-leak tables updated", flush=True)

    if args.l_info_only:
        from analysis.fisher.info_se import info_se_table

        for u in args.units:
            tag = u if u in EMP_UNITS else u
            P, N, m, n, sd, ri = load_unit(u)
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
                    verbose=True,
                )
            unit_dir = out / tag
            unit_dir.mkdir(parents=True, exist_ok=True)
            info = info_se_table(fits, response_index=ri, tag=tag)
            info_path = unit_dir / "info_se.csv"
            if info_path.exists():
                old = pd.read_csv(info_path)
                keep = old[~old["model"].isin(info["model"])]
                info = pd.concat([keep, info], ignore_index=True)
            info.to_csv(info_path, index=False)
            lcmp = l_series_info_compare(fits, ri, sd, tag=tag)
            lcmp["unit"] = tag
            lcmp.to_csv(unit_dir / "l_series_info_compare.csv", index=False)
            l_series_tables.append(lcmp)
            print(f"[emp] {tag} L-series info_se updated", flush=True)

    if args.run:
        for u in args.units:
            tag = u if u in EMP_UNITS else u
            P, N, m, n, sd, ri = load_unit(u)
            res = run_protocol(
                ri, m, n, sd, tag=tag, out_dir=out / tag, skip_mirt=args.skip_mirt
            )
            ext = _one_d_role_extension(res["fits"], ri, sd)
            if len(ext):
                ext["unit"] = tag
                one_d_roles.append(ext)

    all_tables: Dict[str, List[pd.DataFrame]] = {}
    for u in args.units:
        tag = u if u in ("Unit1", "Unit2") else u
        tabs = analyze_unit(tag, out)
        for k, df in tabs.items():
            all_tables.setdefault(k, []).append(df)

    combined = {k: pd.concat(v, ignore_index=True) for k, v in all_tables.items() if v}

    if one_d_roles:
        combined["role_1d_ext"] = pd.concat(one_d_roles, ignore_index=True)
    if pref_summaries:
        combined["preference_leak_summary"] = pd.concat(pref_summaries, ignore_index=True)
    if l_series_tables:
        combined["l_series_info_compare"] = pd.concat(l_series_tables, ignore_index=True)

    for name, df in combined.items():
        path = out / f"emp_{name}.csv"
        df.to_csv(path, index=False)
        print(f"[emp analyze] → {path} ({len(df)} rows)", flush=True)

    # Console summary
    if "fit_ic" in combined:
        print("\n=== 模型拟合比较（BIC） ===", flush=True)
        for unit, g in combined["fit_ic"].groupby("unit"):
            g = g.sort_values("BIC")
            print(f"\n{unit} (P from meta):", flush=True)
            print(g[["model", "LogLik", "param_count", "AIC", "BIC"]].to_string(index=False), flush=True)
            if "ic_winners" in combined:
                w = _ic_winners(g)
                print("  各准则最优:", ", ".join(f"{r.criterion}={r.winner}" for _, r in w.iterrows()), flush=True)

    if "role_2d" in combined:
        print("\n=== 二维模型潜变量角色（相关/偏相关） ===", flush=True)
        cols = ["unit", "model", "r_g_sbar", "r_t_rbar", "r_g_rbar", "r_t_sbar", "r_g_sbar_given_t", "r_t_rbar_given_g"]
        print(combined["role_2d"][cols].to_string(index=False), flush=True)

    if "disentangle_1d" in combined:
        print("\n=== 一维模型潜变量含义（相对 SCRM-r 的 γ, θ） ===", flush=True)
        cols = ["unit", "model", "r_vartheta_t", "r_vartheta_g", "r_vartheta_g_given_t", "r_vartheta_t_given_g"]
        print(combined["disentangle_1d"][cols].to_string(index=False), flush=True)

    if "role_1d_ext" in combined:
        print("\n=== 潜变量与宽严/正确摘要量（含偏相关） ===", flush=True)
        cols = [
            c
            for c in [
                "unit",
                "model",
                "r_v_sbar",
                "r_v_rbar",
                "r_v_sbar_given_theta",
                "r_v_rbar_given_gamma",
                "r_v_gamma_given_theta",
                "r_v_theta_given_gamma",
            ]
            if c in combined["role_1d_ext"].columns
        ]
        print(combined["role_1d_ext"][cols].to_string(index=False), flush=True)

    if "preference_leak_summary" in combined:
        print("\n=== 一维模型偏好性泄漏摘要（相对 SCRM-r γ/θ） ===", flush=True)
        print(combined["preference_leak_summary"].to_string(index=False), flush=True)

    if "info_se" in combined:
        print("\n=== Fisher 四指标摘要 (|θ|≤2) ===", flush=True)
        cols = [
            c
            for c in [
                "unit",
                "model",
                "I_theta_joint",
                "I_gamma_joint",
                "se_theta",
                "se_gamma",
                "kappa_I",
                "mean_det",
            ]
            if c in combined["info_se"].columns
        ]
        if not cols:
            cols = [
                c
                for c in [
                    "unit",
                    "model",
                    "mean_I_theta_given_gamma",
                    "mean_se_theta_given_gamma",
                    "mean_abs_corr_I_gt",
                    "mean_det",
                ]
                if c in combined["info_se"].columns
            ]
        df = combined["info_se"]
        if "unit" not in cols and "tag" in df.columns:
            df = df.rename(columns={"tag": "unit"})
            cols = ["unit" if c == "unit" else c for c in cols]
        sub = df[df["model"].isin(["SCRM-r", "SCRM-h"])] if "model" in df.columns else df
        print(sub[cols].to_string(index=False), flush=True)

    try:
        from analysis.fisher.aggregate import main as fisher_main

        fisher_main(["--emp", str(out)])
    except Exception as exc:  # noqa: BLE001
        print(f"[emp analyze] fisher_metrics_summary skipped: {exc}", flush=True)

    if "l_series_info_compare" in combined:
        print("\n=== L 系列并排比较（信息量 + 角色分离） ===", flush=True)
        cols = [
            c
            for c in [
                "unit",
                "model",
                "mean_se_theta_given_gamma",
                "mean_I_theta_given_gamma",
                "mean_se_gamma_given_theta",
                "mean_abs_corr_I_gt",
                "r_g_sbar",
                "r_t_rbar",
                "r_g_sbar_given_t",
                "r_t_rbar_given_g",
                "r_g_t",
                "mean_psd_theta",
            ]
            if c in combined["l_series_info_compare"].columns
        ]
        df = combined["l_series_info_compare"]
        if "unit" not in cols and "tag" in df.columns:
            df = df.rename(columns={"tag": "unit"})
            cols = ["unit" if c == "unit" else c for c in cols]
        print(df[cols].to_string(index=False), flush=True)

    if "scrm_r_item_params" in combined:
        print("\n=== SCRM-r 题目参数（按 Unit 汇总） ===", flush=True)
        for unit, g in combined["scrm_r_item_params"].groupby("unit"):
            print(f"\n{unit}:", flush=True)
            print(
                g[["item", "m", "n", "a_mean", "rho_mean", "b_mean", "b_sd", "A_max", "R_max"]].to_string(
                    index=False
                ),
                flush=True,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
