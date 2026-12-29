"""Stage 3 of the Sim2 pipeline: collect per-replication fits into analysis tables.

    python -m sim2.summarize

Reads every per-model ``fit_*.json`` under ``output/raw`` and writes:

    output/tables/sim2_all_fits.csv       one row per (replication, model)
    output/tables/sim2_by_cell_model.csv  mean over replications, per kappa cell x model
    output/tables/sim2_convergence.csv    convergence counts per cell x model
    output/tables/sim2_wide_cell.csv      one row per kappa cell, one block of columns per model

Only converged fits enter the averages; non-converged replications are counted
separately and never dropped from the raw table.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import paths  # noqa: F401  (pins BLAS + vendored estimators on sys.path)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config_sim2 as C  # noqa: E402
import protocol_sim2 as PR  # noqa: E402
from sim2 import backend  # noqa: E402
from sim2 import layout  # noqa: E402

MEAN_COLS = (
    "neg2LL", "AIC", "BIC", "CAIC",
    "rho", "q", "n_iter",
    "rmse_phi", "rmse_theta",
    "rmse_phi_signaligned", "rmse_theta_signaligned",
    "abs_phi_phi_true", "abs_phi_theta_true",
    "abs_theta_theta_true", "abs_theta_phi_true",
    "phi_s_partial", "theta_r_partial",
    "phi_r_partial", "theta_s_partial",
    # one-dimensional (R/mirt) models: the two correlations the paper reports
    "uni_r_phi", "uni_r_theta", "abs_uni_r_phi", "abs_uni_r_theta",
    "corr_s_obs", "corr_r_obs",
    "rmse_A_s", "rel_rmse_A_s", "corr_A_s",
    "n_items_used", "runtime_sec",
)

# Sim2 covers four homogeneous item structures, so the item structure is part of
# the grouping key: (4,2) and (6,2) have 8 vs 14 answer states per item, and their
# -2LL are not comparable.  Averaging across structures would silently mix them.
KEY = ["nm", "kappa_s", "kappa_r", "model"]


def _ensure_nm(df: pd.DataFrame) -> pd.DataFrame:
    """Guarantee an ``nm`` column.

    ``sim2.fit`` already writes ``nm`` into every record; older records (and any
    hand-made CSV) may not, so recover it from the replication path instead of
    letting the groupby blow up.
    """
    if "nm" in df.columns and df["nm"].notna().all():
        return df
    if "rep_dir" not in df.columns:
        df = df.copy()
        df["nm"] = "NA"
        return df
    df = df.copy()
    derived = df["rep_dir"].astype(str).str.extract(r"/raw/([0-9]+-[0-9]+)/")[0]
    if "nm" in df.columns:
        df["nm"] = df["nm"].where(df["nm"].notna(), derived)
    else:
        df["nm"] = derived
    df["nm"] = df["nm"].fillna("NA")
    return df


def collect(raw_root: Path) -> pd.DataFrame:
    """Gather every per-(replication, model) record written by ``sim2.fit``.

    Reading the per-model JSON files (rather than a per-replication CSV) is what
    allows the fit stage to schedule one model at a time: workers never write the
    same path, so there is nothing to aggregate or lock here.
    """
    files = sorted(raw_root.glob("**/fit_*.json"))
    if not files:
        return pd.DataFrame()
    rows = []
    stale = 0
    stale_backends: dict = {}
    for f in files:
        rec = layout.read_json(f)
        if not rec or "model" not in rec:
            continue
        # A record written under a different protocol must never enter the summary:
        # e.g. the free-rho runs (protocol "|rhoSCRM1|rhoNRM0") carry one extra
        # parameter, so mixing them with the rho-fixed runs would silently corrupt
        # every q / AIC / BIC comparison.  The same rule keeps two numeric backends
        # apart: a C-kernel fit carries "|backend=native-c", so it is never pooled
        # with numba fits.  Drop and count instead.
        allowed = (PR.PROTOCOL_ID, PR.FIT_PROTOCOL_R)
        if rec.get("protocol") not in allowed:
            stale += 1
            b = str(rec.get("backend", "?"))
            stale_backends[b] = stale_backends.get(b, 0) + 1
            continue
        rows.append(rec)
    if stale:
        detail = "，".join(f"{b}={n}" for b, n in sorted(stale_backends.items()))
        print(f"[Sim2 summarize] 跳过 {stale} 条协议/后端不一致的旧记录（{detail}）"
              f"；当前 {PR.PROTOCOL_ID}", flush=True)
        others = [b for b in stale_backends
                  if b not in ("", "?", PR.BACKEND, "r-mirt")]
        if others:
            print(f"[Sim2 summarize] 想汇总 {'/'.join(others)} 的结果就加 "
                  f"--backend {'/'.join(others)} 重跑本命令。", flush=True)
    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows)
    for c in MEAN_COLS:
        if c not in out.columns:
            out[c] = np.nan
    if "ok" not in out.columns:
        out["ok"] = 0
    if "converged" not in out.columns:
        out["converged"] = 0
    # a non-converged or failed record still carries ok=1 in some fields; normalise
    out["ok"] = out["ok"].fillna(0).astype(int)
    out["converged"] = out["converged"].fillna(0).astype(int)
    return _ensure_nm(out)


def write_per_rep_csv(raw_root: Path, all_df: pd.DataFrame) -> int:
    """Derive the per-replication ``fit_models.csv`` files (race-free).

    ``sim2.fit`` deliberately does not write these, because two workers fitting
    different models of one replication would race on the same file.  Deriving them
    here, single-threaded at the end, gives the same artifact with no contention.
    """
    if all_df.empty or "rep_dir" not in all_df.columns:
        return 0
    n = 0
    for rep_dir, sub in all_df.groupby("rep_dir"):
        try:
            sub.to_csv(Path(rep_dir) / "fit_models.csv", index=False)
            n += 1
        except OSError:
            continue
    return n


def build_tables(all_df: pd.DataFrame, tables: Path) -> None:
    tables.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(tables / "sim2_all_fits.csv", index=False)

    nm_order = {C.nm_tag(*nm): i for i, nm in enumerate(C.NM_CELLS)}
    cell_order = {tuple(k): i for i, k in enumerate(C.KAPPA_CELLS)}

    def sort_cols(df: pd.DataFrame):
        """(structure, kappa cell) sort keys that follow the configured design order."""
        by_nm = [nm_order.get(v, 99) for v in df["nm"]]
        by_cell = [cell_order.get((a, b), 99) for a, b in zip(df.kappa_s, df.kappa_r)]
        return by_nm, by_cell

    conv = (
        all_df.groupby(KEY, as_index=False)
        .agg(n_total=("rep", "count"),
             n_ok=("ok", lambda s: int((s == 1).sum())),
             n_converged=("converged", lambda s: int((s == 1).sum())))
    )
    conv["conv_rate"] = conv["n_converged"] / conv["n_total"].replace(0, np.nan)
    conv["_nmord"], conv["_ord"] = sort_cols(conv)
    conv = conv.sort_values(["_nmord", "_ord", "model"]).drop(columns=["_nmord", "_ord"])
    conv.to_csv(tables / "sim2_convergence.csv", index=False)

    conv_only = all_df[(all_df["ok"] == 1) & (all_df["converged"] == 1)].copy()
    if conv_only.empty:
        print("  没有收敛的拟合，跳过汇总表。", flush=True)
        return

    agg = {c: (c, "mean") for c in MEAN_COLS if c in conv_only.columns}
    by_cell = conv_only.groupby(KEY, as_index=False).agg(**agg, n=("rep", "count"))
    by_cell["_nmord"], by_cell["_ord"] = sort_cols(by_cell)
    by_cell = by_cell.sort_values(["_nmord", "_ord", "model"]).drop(columns=["_nmord", "_ord"])
    by_cell.to_csv(tables / "sim2_by_cell_model.csv", index=False)

    # wide layout: one row per (item structure, kappa cell), blocks of columns per model
    keep = ("neg2LL", "BIC", "CAIC", "rho", "q",
            "rmse_phi_signaligned", "rmse_theta_signaligned",
            "phi_s_partial", "theta_r_partial",
            "uni_r_phi", "uni_r_theta", "corr_s_obs", "corr_r_obs",
            "rmse_A_s", "n_items_used")
    blocks = []
    for model in C.MODELS:
        sub = by_cell[by_cell["model"] == model]
        if sub.empty:
            continue
        cols = {c: f"{model}|{c}" for c in keep if c in sub.columns}
        blocks.append(sub[["nm", "kappa_s", "kappa_r"] + list(cols)].rename(columns=cols))
    if blocks:
        wide = blocks[0]
        for b in blocks[1:]:
            wide = wide.merge(b, on=["nm", "kappa_s", "kappa_r"], how="outer")
        wide["_nmord"], wide["_ord"] = sort_cols(wide)
        wide = wide.sort_values(["_nmord", "_ord"]).drop(columns=["_nmord", "_ord"])
        wide.to_csv(tables / "sim2_wide_cell.csv", index=False)

    # ---- ranking inside each (structure, kappa) cell ----------------------
    rank_rows = []
    for (_nm, ks, kr), sub in by_cell.groupby(["nm", "kappa_s", "kappa_r"]):
        sub = sub.copy()
        if sub.empty:
            continue
        for crit in ("BIC", "CAIC", "AIC", "neg2LL"):
            if crit not in sub.columns:
                continue
            best = float(sub[crit].min())
            sub[f"delta_{crit}"] = sub[crit] - best
            sub[f"rank_{crit}"] = sub[crit].rank(method="min").astype(int)
        sub["best_by_BIC"] = sub["model"] == sub.loc[sub["BIC"].idxmin(), "model"]
        sub["best_by_CAIC"] = sub["model"] == sub.loc[sub["CAIC"].idxmin(), "model"]
        rank_rows.append(sub)
    if rank_rows:
        rank = pd.concat(rank_rows, ignore_index=True)
        cols = ["nm", "kappa_s", "kappa_r", "model", "n",
                "BIC", "delta_BIC", "rank_BIC", "best_by_BIC",
                "CAIC", "delta_CAIC", "rank_CAIC", "best_by_CAIC",
                "neg2LL", "delta_neg2LL"]
        cols = [c for c in cols if c in rank.columns]
        rank = rank.sort_values(["nm", "kappa_s", "kappa_r", "rank_BIC"])
        rank[cols].to_csv(tables / "sim2_model_rank_by_cell.csv", index=False)


def preview(by_cell: pd.DataFrame) -> None:
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    cols = ["nm", "kappa_s", "kappa_r", "model", "n", "BIC", "CAIC", "q", "rho",
            "rmse_phi_signaligned", "rmse_theta_signaligned",
            "phi_s_partial", "theta_r_partial",
            "uni_r_phi", "uni_r_theta"]
    cols = [c for c in cols if c in by_cell.columns]
    print("\n=== 按题目结构 × kappa 格 × 模型的均值 ===")
    print(by_cell[cols].round(3).to_string(index=False))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Sim2 stage 3: summarize fits")
    ap.add_argument("--out", type=Path, default=None, help="output root (default: ./output)")
    ap.add_argument("--backend", default=None, choices=list(backend.CHOICES),
                    help="哪个数值内核跑出来的结果要汇总（默认 auto = 当前环境）。"
                         "拟合记录里带后端签名，换了后端必须用同一个 --backend 汇总。")
    args = ap.parse_args(argv)

    # ``auto`` 只是为了让协议标识与拟合阶段一致；汇总本身不做任何数值计算。
    bkinfo = backend.apply(args.backend, strict=False)
    print(f"[Sim2 summarize] {backend.describe(bkinfo)}", flush=True)
    if bkinfo["effective"] != PR.BACKEND:
        import importlib

        importlib.reload(PR)

    out_root = Path(args.out) if args.out is not None else paths.OUTPUT
    raw_root = out_root / "raw"
    tables = out_root / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    print(f"[Sim2 summarize] protocol={PR.PROTOCOL_ID}", flush=True)
    print(f"[Sim2 summarize] 扫描 {raw_root} ...", flush=True)
    all_df = collect(raw_root)
    if all_df.empty:
        print("[Sim2 summarize] 没找到任何 fit_*.json，先跑 fit。", flush=True)
        return 1

    n_rep_dirs = all_df["rep_dir"].nunique() if "rep_dir" in all_df.columns else "?"
    print(f"[Sim2 summarize] {len(all_df)} 条模型记录，{n_rep_dirs} 个数据集", flush=True)
    written = write_per_rep_csv(raw_root, all_df)
    if written:
        print(f"[Sim2 summarize] 已派生 {written} 个逐 rep 的 fit_models.csv", flush=True)
    build_tables(all_df, tables)

    by_cell = pd.read_csv(tables / "sim2_by_cell_model.csv")
    preview(by_cell)

    conv = pd.read_csv(tables / "sim2_convergence.csv")
    print("\n=== 收敛情况 ===")
    print(conv.round(3).to_string(index=False))

    expected = C.R_REPS
    short = conv[conv["n_total"] < expected]
    if not short.empty:
        print(f"\n注意：以下格子的数据集少于 {expected} 个（还没跑完或中途失败）：")
        print(short.to_string(index=False))

    print(f"\n已写：{tables}")
    for f in ("sim2_all_fits.csv", "sim2_by_cell_model.csv",
              "sim2_convergence.csv", "sim2_wide_cell.csv"):
        p = tables / f
        if p.is_file():
            print(f"  {f}  ({p.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
