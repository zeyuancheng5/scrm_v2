"""Option-level local dependence diagnostics (within-item option pairs).

Tests residual φ after conditioning on SCRM-r EAP (γ̂, θ̂) and
conditional-on-(s,h) exchangeability vs hypergeometric null.

Output: ``output/emp/option_dependence/``.
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from paths import EMP_DATA, OUT_EMP, ROOT, ensure_out_dirs

OPTS = ("A", "B", "C", "D")


def _raw_response_data_dir() -> Path:
    """Directory with omrMapRules.txt / response.txt (may be outside scrm_linked)."""
    sibling = ROOT.parent / "empirical" / "data"
    if (sibling / "response.txt").exists():
        return sibling
    if (EMP_DATA / "response.txt").exists():
        return EMP_DATA
    return sibling


def load_rules(emp_dir: Path | None = None) -> dict[str, str]:
    emp = emp_dir or _raw_response_data_dir()
    rules: dict[str, str] = {}
    for line in (emp / "omrMapRules.txt").read_text().splitlines():
        line = line.strip().replace("'", "").replace("{", "").replace("}", "")
        if not line or "=" not in line:
            continue
        k, v = line.split("=", 1)
        rules[k] = v
    return rules


def rebuild_option_binary(
    emp_dir: Path | None = None,
) -> tuple[np.ndarray, list[str], list[int], list[int], list[int]]:
    emp = emp_dir or _raw_response_data_dir()
    if (EMP_DATA / "Unit1" / "response_option_combination.csv").is_file() and emp_dir is None:
        response_parts = []
        metadata_parts = []
        for unit in ("Unit1", "Unit2"):
            unit_dir = EMP_DATA / unit
            response_parts.append(pd.read_csv(unit_dir / "response_option_combination.csv"))
            metadata_parts.append(pd.read_csv(unit_dir / "item_metadata.csv"))
        responses = pd.concat(response_parts, axis=1).to_numpy(dtype=str)
        metadata = pd.concat(metadata_parts, ignore_index=True)
        keys_list = metadata["answer_key"].astype(str).tolist()
        raw_j = metadata["source_omr_item_index_0based"].astype(int).tolist()
        m_list = metadata["n_correct_options"].astype(int).tolist()
        n_list = metadata["n_options"].astype(int).tolist()
        if any(len(key) != item_m for key, item_m in zip(keys_list, m_list)):
            raise ValueError("Item m does not match corrected answer-key length")
        Y = np.zeros((responses.shape[0], responses.shape[1], len(OPTS)), dtype=np.int8)
        for option_index, option in enumerate(OPTS):
            Y[:, :, option_index] = np.char.find(responses, option) >= 0
        return Y, keys_list, raw_j, m_list, n_list

    rules = load_rules(emp)
    data_ans = [rules[c] for c in (emp / "answer.txt").read_text().strip()]
    raw = [
        line.strip().replace("'", "")
        for line in (emp / "response.txt").read_text().splitlines()
        if line.strip()
    ]
    raw = [r for r in raw if "*" not in r]
    decoded = [[rules[j] for j in r] for r in raw]
    decoded = [row for row in decoded if "E" not in "".join(row)]
    P = len(decoded)

    keep32 = [j for j, ans in enumerate(data_ans) if len(ans) != 1]
    keep = [j for j in keep32 if len(data_ans[j]) != 4]

    Y_list = []
    keys_list: list[str] = []
    raw_j: list[int] = []
    m_list: list[int] = []
    n_list: list[int] = []
    for j in keep:
        ans = data_ans[j]
        keys_list.append("".join(sorted(ans)))
        raw_j.append(j)
        m_list.append(len(ans))
        n_list.append(4)
        block = np.zeros((P, 4), dtype=np.int8)
        for p, row in enumerate(decoded):
            resp = row[j]
            for k, opt in enumerate(OPTS):
                block[p, k] = 1 if opt in resp else 0
        Y_list.append(block)
    Y = np.stack(Y_list, axis=1)
    return Y, keys_list, raw_j, m_list, n_list


def is_key(keys: str, opt: str) -> bool:
    return opt in keys


def residualize(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    X1 = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X1, y.astype(float), rcond=None)
    return y.astype(float) - X1 @ beta


def phi_coef(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def pair_null_prob_given_sh(m: int, n: int, s: int, h: int, t: str) -> float | None:
    from math import comb

    w = s - h
    nd = n - m
    if h < 0 or w < 0 or h > m or w > nd:
        return None
    n_sub = comb(m, h) * comb(nd, w)
    if n_sub == 0:
        return None
    if t == "KK":
        if m < 2 or h < 2:
            return 0.0
        return comb(m - 2, h - 2) * comb(nd, w) / n_sub
    if t == "DD":
        if nd < 2 or w < 2:
            return 0.0
        return comb(m, h) * comb(nd - 2, w - 2) / n_sub
    if t == "KD":
        if m < 1 or nd < 1 or h < 1 or w < 1:
            return 0.0
        return comb(m - 1, h - 1) * comb(nd - 1, w - 1) / n_sub
    raise ValueError(t)


def _bh_adjust(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    idx = np.where(ok)[0]
    order = np.argsort(p[idx])
    ranked = p[idx][order]
    m = len(ranked)
    adj = ranked * m / (np.arange(1, m + 1))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    out[idx[order]] = adj
    return out


def _summarize_by_type(df: pd.DataFrame, val: str, qcol: str | None = None, thr: float = 0.05):
    rows = []
    for (u, pt), g in df.groupby(["unit", "pair_type"]):
        rows.append(
            {
                "unit": u,
                "pair_type": pt,
                "n_pairs": len(g),
                f"mean_{val}": g[val].mean(),
                f"median_{val}": g[val].median(),
                f"max_abs_{val}": g[val].abs().max(),
                "frac_q05": float((g[qcol] < thr).mean()) if qcol else np.nan,
                "n_sig_q05": int((g[qcol] < thr).sum()) if qcol else np.nan,
            }
        )
    return pd.DataFrame(rows)


def run_option_dependence(
    *,
    out_dir: Path | None = None,
    latent_path: Path | None = None,
    emp_dir: Path | None = None,
) -> Path:
    """Run option-level dependence analysis; write CSV bundle."""
    ensure_out_dirs()
    out = Path(out_dir) if out_dir is not None else OUT_EMP / "option_dependence"
    out.mkdir(parents=True, exist_ok=True)

    lat_path = (
        Path(latent_path)
        if latent_path is not None
        else OUT_EMP / "latent_corr" / "person_latents_scrm_h.csv"
    )

    Y, keys_list, raw_j, m_list, n_list = rebuild_option_binary(emp_dir)
    P, N, _ = Y.shape

    m_pack = pd.read_csv(ROOT / "data" / "item_m.csv").iloc[0].to_numpy()
    n_pack = pd.read_csv(ROOT / "data" / "item_n.csv").iloc[0].to_numpy()
    musk = m_pack != n_pack
    tc = pd.read_csv(ROOT / "data" / "total_choice.csv").to_numpy()[:, musk]
    cc = pd.read_csv(ROOT / "data" / "correct_choice.csv").to_numpy()[:, musk]
    s_hat = Y.sum(axis=2)
    h_hat = np.zeros_like(s_hat)
    for j, keys in enumerate(keys_list):
        key_idx = [OPTS.index(o) for o in OPTS if o in keys]
        h_hat[:, j] = Y[:, j, key_idx].sum(axis=1)

    lat = pd.read_csv(lat_path)
    assert len(lat) == P, f"latent rows {len(lat)} != P={P}"

    rows_res: list[dict] = []
    for unit, sl, gcol, tcol in (
        ("Unit1", slice(0, 14), "U1_SCRM-r_g", "U1_SCRM-r_t"),
        ("Unit2", slice(14, None), "U2_SCRM-r_g", "U2_SCRM-r_t"),
    ):
        g = lat[gcol].to_numpy()
        t = lat[tcol].to_numpy()
        X = np.column_stack([g, t])
        item_ids = list(range(sl.start or 0, sl.stop if sl.stop is not None else N))

        for j_local, j in enumerate(item_ids):
            keys = keys_list[j]
            m, n = m_list[j], n_list[j]
            Yj = Y[:, j, :]
            s = s_hat[:, j]
            h = h_hat[:, j]
            R = np.column_stack([residualize(Yj[:, k], X) for k in range(4)])

            for a, b in combinations(range(4), 2):
                oa, ob = OPTS[a], OPTS[b]
                ka, kb = is_key(keys, oa), is_key(keys, ob)
                ptype = "KK" if ka and kb else ("DD" if (not ka and not kb) else "KD")

                raw_phi = phi_coef(Yj[:, a], Yj[:, b])
                res_phi = phi_coef(R[:, a], R[:, b])
                if np.isfinite(res_phi) and abs(res_phi) < 0.999:
                    z = np.arctanh(res_phi) * np.sqrt(P - 3)
                    pval = 2 * stats.norm.sf(abs(z))
                else:
                    z, pval = float("nan"), float("nan")

                both = ((Yj[:, a] == 1) & (Yj[:, b] == 1)).sum()
                rows_res.append(
                    {
                        "unit": unit,
                        "item": j_local + 1,
                        "item_global": j,
                        "raw_item": raw_j[j],
                        "m": m,
                        "keys": keys,
                        "opt_a": oa,
                        "opt_b": ob,
                        "pair_type": ptype,
                        "p_a": float(Yj[:, a].mean()),
                        "p_b": float(Yj[:, b].mean()),
                        "p_both": both / P,
                        "raw_phi": raw_phi,
                        "resid_phi": res_phi,
                        "resid_z": z,
                        "resid_p": pval,
                    }
                )

    df_res = pd.DataFrame(rows_res)
    df_res["resid_q"] = np.nan
    for u in df_res.unit.unique():
        msk = df_res.unit == u
        df_res.loc[msk, "resid_q"] = _bh_adjust(df_res.loc[msk, "resid_p"].to_numpy())

    rows_exch2: list[dict] = []
    for unit, sl, gcol, tcol in (
        ("Unit1", slice(0, 14), "U1_SCRM-r_g", "U1_SCRM-r_t"),
        ("Unit2", slice(14, None), "U2_SCRM-r_g", "U2_SCRM-r_t"),
    ):
        item_ids = list(range(sl.start or 0, sl.stop if sl.stop is not None else N))
        for j_local, j in enumerate(item_ids):
            keys = keys_list[j]
            m, n = m_list[j], n_list[j]
            Yj = Y[:, j, :]
            s = s_hat[:, j]
            h = h_hat[:, j]
            for a, b in combinations(range(4), 2):
                oa, ob = OPTS[a], OPTS[b]
                ka, kb = is_key(keys, oa), is_key(keys, ob)
                ptype = "KK" if ka and kb else ("DD" if (not ka and not kb) else "KD")
                chi = 0.0
                df_cells = 0
                n_used = 0
                wsum = 0.0
                wdev = 0.0
                for ss in range(1, n + 1):
                    for hh in range(0, m + 1):
                        if hh > ss or (ss - hh) > (n - m):
                            continue
                        mask = (s == ss) & (h == hh)
                        nc = int(mask.sum())
                        if nc < 20:
                            continue
                        p0 = pair_null_prob_given_sh(m, n, ss, hh, ptype)
                        if p0 is None:
                            continue
                        obs_n = int(((Yj[mask, a] == 1) & (Yj[mask, b] == 1)).sum())
                        e = p0 * nc
                        v = p0 * (1 - p0) * nc
                        if v < 1e-8:
                            continue
                        chi += (obs_n - e) ** 2 / v
                        df_cells += 1
                        n_used += nc
                        wsum += nc
                        wdev += (obs_n - e)
                if df_cells == 0:
                    continue
                rows_exch2.append(
                    {
                        "unit": unit,
                        "item": j_local + 1,
                        "item_global": j,
                        "keys": keys,
                        "opt_a": oa,
                        "opt_b": ob,
                        "pair_type": ptype,
                        "n_cells": df_cells,
                        "n_persons_in_cells": n_used,
                        "mean_excess_rate": (wdev / wsum) if wsum else np.nan,
                        "chi2": chi,
                        "chi2_p": float(stats.chi2.sf(chi, df_cells)),
                    }
                )

    df_exch2 = pd.DataFrame(rows_exch2)
    df_exch2["chi2_q"] = np.nan
    for u in df_exch2.unit.unique():
        msk = df_exch2.unit == u
        df_exch2.loc[msk, "chi2_q"] = _bh_adjust(df_exch2.loc[msk, "chi2_p"].to_numpy())

    df_res.to_csv(out / "pair_resid_phi.csv", index=False)
    df_exch2.to_csv(out / "pair_exchangeability.csv", index=False)

    s1 = _summarize_by_type(df_res, "resid_phi", "resid_q")
    s1b = _summarize_by_type(df_res, "raw_phi")
    s2 = _summarize_by_type(df_exch2, "mean_excess_rate", "chi2_q")
    s1.to_csv(out / "summary_resid_phi_by_type.csv", index=False)
    s1b.to_csv(out / "summary_raw_phi_by_type.csv", index=False)
    s2.to_csv(out / "summary_exchangeability_by_type.csv", index=False)

    top = df_res.reindex(df_res.resid_phi.abs().sort_values(ascending=False).index).head(20)
    top.to_csv(out / "top20_resid_phi.csv", index=False)
    top2 = df_exch2.reindex(df_exch2.chi2.sort_values(ascending=False).index).head(20)
    top2.to_csv(out / "top20_exchangeability.csv", index=False)

    item_max = (
        df_res.groupby(["unit", "item", "keys"])
        .agg(
            max_abs_resid_phi=("resid_phi", lambda x: x.abs().max()),
            mean_abs_resid_phi=("resid_phi", lambda x: x.abs().mean()),
            n_sig=("resid_q", lambda x: int((x < 0.05).sum())),
        )
        .reset_index()
        .sort_values(["unit", "max_abs_resid_phi"], ascending=[True, False])
    )
    item_max.to_csv(out / "item_max_resid_phi.csv", index=False)

    print(f"P={P} N_mamc={N}; wrote → {out}", flush=True)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Option-level dependence vs SCRM-r")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--latent", type=Path, default=None, help="person_latents CSV")
    ap.add_argument("--emp-dir", type=Path, default=None, help="raw response.txt directory")
    args = ap.parse_args(list(argv) if argv is not None else None)
    run_option_dependence(out_dir=args.out, latent_path=args.latent, emp_dir=args.emp_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
