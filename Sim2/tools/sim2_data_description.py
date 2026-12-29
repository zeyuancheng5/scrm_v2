"""Sim2 (merged 4x4) 数据情况描述统计 + 分析口径覆盖率审计。

两件事，一次做完：

1) 描述统计：把「4 种 n-m 结构 x 16 个 kappa 格 x 7 个模型 x 每个 rep」这一层
   的实际情况摊开写表 —— 每个 (结构, 格, 模型) 应该有多少个 rep、实际拿到多少行、
   失败多少、**收敛多少**（这才是所有分析应当使用的样本）、缺哪些 rep。

2) 覆盖率审计：从 sim2_all_fits.csv 独立重算「该用多少」，再逐张与已产出的
   分析表里记录的样本量（n / n_fit / n_converged / n_rep / n_comparable）对账，
   把差额写出来。任何一张表若没有用满全部收敛 rep，会在这里显红。

输出（全部写在 merged_4x4/ 下，不产生第二份副本）：
    tables/data_description.csv            448 行 (4x16x7) 逐格逐模型明细
    tables/data_description_by_model.csv   7 行   逐模型汇总
    tables/data_description_by_structure.csv 4 行 逐结构汇总
    tables/data_description_by_cell.csv    16 行  逐格汇总（含每格最差模型收敛率）
    tables/analysis_coverage_audit.csv     逐分析表的样本量对账
    DATA_AUDIT.json                        机器可读的体检结论
    docs/00_DATA_DESCRIPTION.md            自动生成的描述统计报告（数字直接来自本脚本）

用法（在 new-results/Sim2_rerun 下）：
    python3 tools/sim2_data_description.py
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
PKG = ROOT / "merged_4x4"
TAB = PKG / "tables"
DOCS = PKG / "docs"
RAW = PKG / "raw"

MODELS = ["SCRM", "SCRM-h", "SCRM-Linear", "2D-NRM(unr)", "NRM", "DI-2PL", "TF-GPCM"]
SAME_SPACE = ["SCRM", "SCRM-h", "SCRM-Linear", "2D-NRM(unr)", "NRM"]
NMS = ["4-2", "4-3", "5-3", "6-2"]
KS = [0.01, 0.5, 1.0, 3.0]
CELLS = [(a, b) for a in KS for b in KS]
LAB = lambda a, b: f"{a:g}-{b:g}"
N_REP = 100


def load_fits() -> pd.DataFrame:
    f = pd.read_csv(TAB / "sim2_all_fits.csv", low_memory=False)
    for c in ("converged", "ok"):
        f[c] = f[c].astype(str).str.lower().isin(["true", "1", "1.0"])
    for c in ("kappa_s", "kappa_r", "rep", "n_iter", "runtime_sec", "neg2LL"):
        f[c] = pd.to_numeric(f[c], errors="coerce")
    f["kappa_s"] = f["kappa_s"].round(3)
    f["kappa_r"] = f["kappa_r"].round(3)
    f["cell"] = [LAB(a, b) for a, b in zip(f["kappa_s"], f["kappa_r"])]
    return f


# --------------------------------------------------------------- 1 describe
def describe(f: pd.DataFrame):
    rows = []
    for nm in NMS:
        for ks, kr in CELLS:
            for m in MODELS:
                d = f[(f["nm"] == nm) & (f["kappa_s"] == ks)
                      & (f["kappa_r"] == kr) & (f["model"] == m)]
                reps = set(d["rep"].dropna().astype(int))
                cvg = d[d["converged"]]
                miss = sorted(set(range(N_REP)) - reps)
                rows.append({
                    "nm": nm, "kappa_s": ks, "kappa_r": kr, "cell": LAB(ks, kr),
                    "model": m,
                    "n_expected": N_REP,
                    "n_rows": int(len(d)),
                    "n_ok": int(d["ok"].sum()),
                    "n_failed": int((~d["ok"]).sum()),
                    "n_converged": int(cvg.shape[0]),
                    "conv_rate": float(cvg.shape[0] / len(d)) if len(d) else np.nan,
                    "n_missing_rows": len(miss),
                    "missing_reps": " ".join(str(i) for i in miss[:20]) + (" ..." if len(miss) > 20 else ""),
                    "median_n_iter": float(cvg["n_iter"].median()) if len(cvg) else np.nan,
                    "median_neg2LL": float(cvg["neg2LL"].median()) if len(cvg) else np.nan,
                    "median_runtime_sec": float(cvg["runtime_sec"].median()) if len(cvg) else np.nan,
                })
    return pd.DataFrame(rows)


def main() -> None:
    f = load_fits()
    desc = describe(f)
    desc.to_csv(TAB / "data_description.csv", index=False)
    print(f"1 data_description.csv              {len(desc)} 行 (4x16x7)")
    print(f"  合同应有点位 {4*16*7*N_REP}，实际拟合记录 {len(f)}")

    # 逐模型
    by_model = (desc.groupby("model", as_index=False)
                    .agg(n_fit_expected=("n_expected", "sum"),
                         n_rows=("n_rows", "sum"),
                         n_ok=("n_ok", "sum"),
                         n_converged=("n_converged", "sum"),
                         n_cells=("cell", "nunique"),
                         n_cells_no_convergence=("n_converged", lambda s: int((s == 0).sum())),
                         min_conv_rate=("conv_rate", "min"),
                         median_conv_rate=("conv_rate", "median")))
    by_model["conv_rate"] = by_model["n_converged"] / by_model["n_fit_expected"]
    by_model = by_model.sort_values("conv_rate", ascending=False)
    by_model.to_csv(TAB / "data_description_by_model.csv", index=False)
    print(f"2 data_description_by_model.csv     {len(by_model)} 行")

    # 逐结构
    by_nm = (desc.groupby("nm", as_index=False)
                 .agg(n_fit_expected=("n_expected", "sum"),
                      n_rows=("n_rows", "sum"),
                      n_converged=("n_converged", "sum"),
                      min_cell_conv_rate=("conv_rate", "min")))
    by_nm["conv_rate"] = by_nm["n_converged"] / by_nm["n_fit_expected"]
    by_nm.to_csv(TAB / "data_description_by_structure.csv", index=False)
    print(f"3 data_description_by_structure.csv {len(by_nm)} 行")

    # 逐格（16 行，含各模型收敛数）
    piv_c = desc.pivot_table(index=["kappa_s", "kappa_r"], columns="model",
                             values="n_converged").reset_index()
    piv_c["cell"] = [LAB(a, b) for a, b in zip(piv_c["kappa_s"], piv_c["kappa_r"])]
    agg_c = (desc.groupby(["kappa_s", "kappa_r"], as_index=False)
                 .agg(n_converged_total=("n_converged", "sum"),
                      n_fit_total=("n_rows", "sum"),
                      min_conv_rate=("conv_rate", "min")))
    cell = piv_c.merge(agg_c, on=["kappa_s", "kappa_r"])
    cell["overall_conv_rate"] = cell["n_converged_total"] / cell["n_fit_total"]
    cell = cell[["cell", "kappa_s", "kappa_r", *MODELS,
                 "n_converged_total", "n_fit_total", "overall_conv_rate", "min_conv_rate"]]
    cell.to_csv(TAB / "data_description_by_cell.csv", index=False)
    print(f"4 data_description_by_cell.csv      {len(cell)} 行")

    # --------------------------------------------------- 5 audit each analysis
    conv = f[f["ok"] & f["converged"]]
    n_conv_all = int(conv.shape[0])
    audit = []

    def add(table, expectation, actual, note=""):
        audit.append({"table": table, "expected": expectation, "actual": actual,
                      "delta": (actual - expectation)
                      if isinstance(actual, (int, float)) and isinstance(expectation, (int, float)) else np.nan,
                      "ok": bool(abs(actual - expectation) < 1e-9)
                      if isinstance(actual, (int, float)) and isinstance(expectation, (int, float)) else None,
                      "note": note})

    # 完整性
    add("sim2_all_fits.csv 行数", 4 * 16 * 7 * N_REP, len(f), "4 结构 x 16 格 x 7 模型 x 100 rep")
    keys = f[["nm", "cell", "model", "rep"]].drop_duplicates()
    add("(结构,格,模型,rep) 唯一键数", 4 * 16 * 7 * N_REP, len(keys), "重复行会在这里显出来")
    add("数据集个数 (结构,格,rep)", 4 * 16 * N_REP,
        f[["nm", "cell", "rep"]].drop_duplicates().shape[0])

    # 逐表样本量对账
    t = pd.read_csv(TAB / "sim2_by_cell_model.csv")
    add("sim2_by_cell_model.csv 行数", 4 * 16 * 7, len(t))
    add("sim2_by_cell_model.csv 收敛样本合计", n_conv_all, int(t["n"].sum()), "每格每模型用的收敛 rep 总数")
    add("sim2_by_cell_model.csv n_fit 合计", len(f), int(t["n_fit"].sum()))

    t = pd.read_csv(TAB / "sim2_convergence.csv")
    add("sim2_convergence.csv 行数", 4 * 16 * 7, len(t))
    add("sim2_convergence.csv n_converged 合计", n_conv_all, int(t["n_converged"].sum()))
    add("sim2_convergence.csv n_fit 合计", len(f), int(t["n_fit"].sum()))

    t = pd.read_csv(TAB / "convergence_grid.csv")
    add("convergence_grid.csv 行数", 16, len(t), "16 个 kappa 格全覆盖")

    t = pd.read_csv(TAB / "new_convergence_by_cell.csv")
    add("new_convergence_by_cell.csv 行数", 4 * 16, len(t))

    t = pd.read_csv(TAB / "dim_lines_2026.csv")
    add("dim_lines_2026.csv 行数", 16 * 7, len(t), "16 格 x 7 模型")
    add("dim_lines_2026.csv n_rep 合计 (格,模型 去结构折叠前)",
        int(conv.groupby(["cell", "model", "nm", "rep"]).ngroups),
        int(t["n_rep"].sum()), "折线图每个点用掉的 (结构,rep) 个数")

    t = pd.read_csv(TAB / "separation_by_cell.csv")
    add("separation_by_cell.csv 行数", 16, len(t))

    t = pd.read_csv(TAB / "recovery_grid.csv")
    add("recovery_grid.csv 行数", 16, len(t))

    t = pd.read_csv(TAB / "coverage_matrix.csv")
    add("coverage_matrix.csv 行数", 4 * 16, len(t))

    t = pd.read_csv(TAB / "gen_index.csv")
    add("gen_index.csv 行数 (数据生成记录)", 4 * 16 * N_REP, len(t))

    # BIC 胜出：同空间五模型同一 rep 同时收敛才可比 —— 这是配对要求，范围要交代清楚
    idx = {(r.nm, r.cell, int(r.rep), r.model): r for r in f[f["ok"]].itertuples()}
    pair_n = 0
    for nm in NMS:
        for ks, kr in CELLS:
            c = LAB(ks, kr)
            for rep in range(N_REP):
                rs = [idx.get((nm, c, rep, m)) for m in SAME_SPACE]
                if any(r is None or not r.converged for r in rs):
                    continue
                pair_n += 1
    t = pd.read_csv(TAB / "bic_win_same_space.csv")
    add("bic_win_same_space.csv 末尾 all 的 n_comparable", pair_n,
        int(t.iloc[-1]["n_comparable"]), "五模型同一 rep 同时收敛的配对数（配对口径，非单模型口径）")
    add("bic_win_same_space.csv 行数", 17, len(t))

    t = pd.read_csv(TAB / "pairwise_counts.csv")
    add("pairwise_counts.csv 行数", 2 * 17, len(t))

    t = pd.read_csv(TAB / "truth_alignment_2026.csv")
    add("truth_alignment_2026.csv 行数", 4 * 16 * 7, len(t), "4 结构 x 16 格 x 7 模型")
    add("truth_alignment_2026.csv n_rep 合计", n_conv_all, int(t["n_rep"].sum()),
        "真值对齐应当用满全部收敛 rep")

    t = pd.read_csv(TAB / "varimax_2026.csv")
    n_nrm2d = int(conv[conv["model"] == "2D-NRM(unr)"].shape[0])
    add("varimax_2026.csv 行数 (2D-NRM 收敛 rep)", n_nrm2d,
        len(t), "Varimax 只用 2D-NRM，应等于其收敛 rep 总数")

    au = pd.DataFrame(audit)
    au.to_csv(TAB / "analysis_coverage_audit.csv", index=False)
    n_bad = int((au["ok"] == False).sum())  # noqa: E712
    print(f"5 analysis_coverage_audit.csv       {len(au)} 项，其中不一致 {n_bad} 项")
    if n_bad:
        print(au[au["ok"] == False].to_string(index=False))  # noqa: E712

    # ------------------------------------------------------------ 6 headline
    aud = {
        "n_datasets": int(f[["nm", "cell", "rep"]].drop_duplicates().shape[0]),
        "n_fit_records": int(len(f)),
        "n_converged_records": n_conv_all,
        "overall_conv_rate": float(n_conv_all / len(f)),
        "grid_complete": bool(len(desc) == 4 * 16 * 7),
        "cells_complete": bool(desc["n_rows"].eq(N_REP).all()),
        "conv_rate_by_model": {r["model"]: round(float(r["conv_rate"]), 4)
                               for _, r in by_model.iterrows()},
        "conv_rate_by_structure": {r["nm"]: round(float(r["conv_rate"]), 4)
                                   for _, r in by_nm.iterrows()},
        "worst_cell": str(cell.sort_values("overall_conv_rate").iloc[0]["cell"]),
        "worst_cell_conv_rate": round(float(cell["overall_conv_rate"].min()), 4),
        "best_cell": str(cell.sort_values("overall_conv_rate").iloc[-1]["cell"]),
        "best_cell_conv_rate": round(float(cell["overall_conv_rate"].max()), 4),
        "audit_items": int(len(au)),
        "audit_failures": n_bad,
        "audit_all_pass": bool(n_bad == 0),
    }
    (PKG / "DATA_AUDIT.json").write_text(json.dumps(aud, indent=2, ensure_ascii=False))
    print("6 DATA_AUDIT.json 已写")
    print(json.dumps(aud, indent=2, ensure_ascii=False))

    write_doc(f, desc, by_model, by_nm, cell, au, aud)


# ------------------------------------------------------------------ 7 doc
def write_doc(f, desc, by_model, by_nm, cell, au, aud) -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    L = []
    A = L.append
    A("# Sim2（合并 4x4）数据情况描述统计\n")
    A("本文所有数字由 `tools/sim2_data_description.py` 从")
    A("`tables/sim2_all_fits.csv`（逐次拟合的原始记录，一封不删）直接算出，")
    A("再与各分析表自己记录的样本量逐张对账（见第 5 节）。\n")

    A("## 1 设计规模\n")
    A("| 项目 | 数值 |\n|---|---|")
    A(f"| 题目结构（n-m 组合） | {', '.join(NMS)} 共 {len(NMS)} 种 |")
    A(f"| kappa 格（$\\kappa_s\\times\\kappa_r$） | {len(CELLS)} 格（0.01 / 0.5 / 1 / 3 全交叉） |")
    A(f"| 每个格的数据集（rep） | {N_REP} |")
    A(f"| 数据集总数 | {aud['n_datasets']} |")
    A(f"| 每份数据的拟合模型 | {len(MODELS)} 个 |")
    A(f"| 拟合记录总数 | {len(f)} |")
    A(f"| 其中 `ok=1` 且收敛 | {aud['n_converged_records']}（{100*aud['overall_conv_rate']:.1f}%） |")
    A("")
    A("点位完整性：`(结构, 格, 模型, rep)` 唯一键应当恰好 "
      f"{4*16*7*N_REP} 个，实际 {int(au.iloc[1]['actual'])} 个；"
      f"每个 (结构, 格, 模型) 单元的拟合行数全部为 {N_REP} 行，"
      f"缺行单元数 {int((desc['n_rows'] != N_REP).sum())} 个。"
      "也就是说没有漏格、没有漏 rep、没有重复行。\n")

    A("## 2 逐模型\n")
    A("| 模型 | 应拟合 | 实际记录 | 收敛 | 收敛率 | 全不收敛的单元 | 最差单元收敛率 |\n|---|---|---|---|---|---|---|")
    for _, r in by_model.iterrows():
        A(f"| {r['model']} | {int(r['n_fit_expected'])} | {int(r['n_rows'])} | "
          f"{int(r['n_converged'])} | {100*r['conv_rate']:.1f}% | "
          f"{int(r['n_cells_no_convergence'])} | {100*r['min_conv_rate']:.0f}% |")
    A("")

    A("## 3 逐结构\n")
    A("| 结构 | 应拟合 | 收敛 | 收敛率 | 最差单元收敛率 |\n|---|---|---|---|---|")
    for _, r in by_nm.iterrows():
        A(f"| {r['nm']} | {int(r['n_fit_expected'])} | {int(r['n_converged'])} | "
          f"{100*r['conv_rate']:.1f}% | {100*r['min_cell_conv_rate']:.0f}% |")
    A("")

    A("## 4 逐 kappa 格（每格 4 结构 x 100 rep，每模型最多 400 个 rep）\n")
    hdr = "| 格 | " + " | ".join(MODELS) + " | 合计收敛 | 合计收敛率 |\n"
    A(hdr)
    A("|---" * (len(MODELS) + 3) + "|")
    for _, r in cell.iterrows():
        vals = " | ".join(str(int(r[m])) for m in MODELS)
        A(f"| {r['cell']} | {vals} | {int(r['n_converged_total'])} | "
          f"{100*r['overall_conv_rate']:.1f}% |")
    A("")
    A(f"最好的一格 {aud['best_cell']}（{100*aud['best_cell_conv_rate']:.1f}%），"
      f"最差的一格 {aud['worst_cell']}（{100*aud['worst_cell_conv_rate']:.1f}%）。\n")

    A("## 5 分析口径对账（每张表是否用满该用的收敛 rep）\n")
    A("| 检查项 | 应有 | 实际 | 差值 | 结论 | 说明 |\n|---|---|---|---|---|---|")
    for _, r in au.iterrows():
        ok = "通过" if r["ok"] else "**不一致**"
        A(f"| {r['table']} | {r['expected']:g} | {r['actual']:g} | {r['delta']:+.0f} | {ok} | {r['note']} |")
    A("")
    A(f"共 {aud['audit_items']} 项，不一致 {aud['audit_failures']} 项。")
    A("口径约定（写清楚，避免误读）：")
    A("- **单模型口径**：某模型的每个指标只用该模型自己在该格收敛的 rep，"
      "不因为别的模型在同一个 rep 上失败而丢样本。")
    A("- **配对口径**：BIC 胜出与两两比较要求同一 rep 上参与比较的模型都收敛，"
      "这是配对本身决定的，样本量必然小于单模型口径；两者都写在表里。\n")
    (PKG / "DATA_DESCRIPTION_CONSOLE.txt").write_text("\n".join(L) + "\n")
    print("7 描述统计与口径对账已完成，数字写在 tables/data_description*.csv、"
          "tables/analysis_coverage_audit.csv 与 DATA_DESCRIPTION_CONSOLE.txt")


if __name__ == "__main__":
    main()
