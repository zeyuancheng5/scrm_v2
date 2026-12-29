"""Likelihood-geometry diagnostics: SCRM-h vs SCRM-r on empirical units.

Computes person-level Δℓ, Vuong-style z, model–model Jeffreys J,
and fitted preference-channel residual ||R_⊥C||/||R||.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from estimators.scrm_h.estep import _softmax_logp_obs, build_cached_bundles
from estimators.scrm_h.fit_ar import fit_scrm_h
from estimators.scrm_h.lik import prob_from_design
from estimators.scrm_h.models_ar import channel_AC_ar, make_scrm_h_specs
from estimators.scrm_h.quadrature import ghnodes_2d
from estimators.scrm_r.fit_ar import fit_scrm_r_ar
from estimators.scrm_r.models_ar import channel_AR_ar, make_scrm_r_specs
from paths import OUT_EMP, ensure_out_dirs, unit_out_dir


@dataclass
class LikGeometrySummary:
    unit: str
    P: int
    N: int
    ll_scrm_h: float
    ll_scrm_r: float
    delta_ll_total: float  # SCRM_r − SCRM_h
    delta_ll_mean: float
    delta_ll_sd: float
    delta_ll_p50: float
    delta_ll_p05: float
    delta_ll_p95: float
    frac_scrm_r_better: float
    vuong_z: float
    jeffreys_sum: float
    jeffreys_mean: float
    channel_corr_mean: float
    channel_angle_deg_mean: float
    r_perp_frac_mean: float
    design_corr_hr_mean: float


def _person_ll(
    params: Sequence[np.ndarray],
    response_index: np.ndarray,
    bundles: Sequence,
    weight: np.ndarray,
) -> np.ndarray:
    N = len(params)
    P = response_index.shape[0]
    K = bundles[0].X.shape[0]
    itemsum = np.zeros((K, P), dtype=np.float64)
    for i in range(N):
        X = np.ascontiguousarray(bundles[i].X, dtype=np.float64)
        off = np.ascontiguousarray(bundles[i].offset, dtype=np.float64)
        beta = np.asarray(params[i], dtype=np.float64)
        resp = np.ascontiguousarray(response_index[:, i], dtype=np.int64)
        itemsum += _softmax_logp_obs(X, off, beta, resp)
    itemsum += np.log(np.maximum(weight, 1e-300))[:, None]
    return logsumexp(itemsum, axis=0)


def _design_corr_hr(state_design: Sequence) -> float:
    vals: List[float] = []
    for states in state_design:
        sh = np.asarray([(h, 2 * h - s) for s, h in states], dtype=np.float64)
        if sh.shape[0] < 3 or sh.std(axis=0).min() < 1e-12:
            continue
        vals.append(float(np.corrcoef(sh[:, 0], sh[:, 1])[0, 1]))
    return float(np.nanmean(vals)) if vals else float("nan")


def analyze_unit_lik_geometry(
    unit: str,
    P: int,
    N: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence,
    response_index: np.ndarray,
    *,
    K: int = 21,
    verbose: bool = False,
) -> Tuple[LikGeometrySummary, pd.DataFrame, Dict[str, np.ndarray]]:
    m = list(m_design)
    n = list(n_design)
    sd = list(state_design)
    ri = np.asarray(response_index, dtype=np.int64, order="C")

    out_a = fit_scrm_h(P, N, m, n, sd, ri, verbose=verbose)
    out_r = fit_scrm_r_ar(P, N, m, n, sd, ri, verbose=verbose)
    specs_a = make_scrm_h_specs(m, n, sd)
    specs_r = make_scrm_r_specs(m, n, sd)
    (th0, th1), weight = ghnodes_2d(cov=0.0, K=K)
    bun_a = build_cached_bundles(specs_a, th0, th1)
    bun_r = [sp.build_design(th0, th1) for sp in specs_r]

    ll_a = _person_ll(out_a["params"], ri, bun_a, weight)
    ll_r = _person_ll(out_r["params"], ri, bun_r, weight)
    d = ll_r - ll_a
    se = float(d.std(ddof=1) / np.sqrt(P))
    vuong_z = float(d.mean() / se) if se > 0 else float("nan")

    corrs: List[float] = []
    angs: List[float] = []
    resid: List[float] = []
    J_items: List[float] = []
    for i, (spa, spr) in enumerate(zip(specs_a, specs_r)):
        _, C = channel_AC_ar(spa, out_a["params"][i])
        _, R = channel_AR_ar(spr, out_r["params"][i])
        C = np.asarray(C, dtype=np.float64)
        R = np.asarray(R, dtype=np.float64)
        if np.linalg.norm(C) < 1e-12 or np.linalg.norm(R) < 1e-12:
            continue
        corrs.append(float(np.corrcoef(C, R)[0, 1]))
        cos = float(np.clip(np.dot(C, R) / (np.linalg.norm(C) * np.linalg.norm(R)), -1, 1))
        angs.append(float(np.degrees(np.arccos(abs(cos)))))
        proj = (np.dot(R, C) / np.dot(C, C)) * C
        resid.append(float(np.linalg.norm(R - proj) / np.linalg.norm(R)))

        pA = prob_from_design(bun_a[i], out_a["params"][i])
        pR = prob_from_design(bun_r[i], out_r["params"][i])
        pA = np.clip(pA, 1e-12, None)
        pA /= pA.sum(axis=1, keepdims=True)
        pR = np.clip(pR, 1e-12, None)
        pR /= pR.sum(axis=1, keepdims=True)
        kl_ar = np.sum(pA * np.log(pA / pR), axis=1)
        kl_ra = np.sum(pR * np.log(pR / pA), axis=1)
        J_items.append(float(np.dot(weight, kl_ar + kl_ra)))

    J_items_arr = np.asarray(J_items, dtype=np.float64)
    summary = LikGeometrySummary(
        unit=unit,
        P=int(P),
        N=int(N),
        ll_scrm_h=float(ll_a.sum()),
        ll_scrm_r=float(ll_r.sum()),
        delta_ll_total=float(d.sum()),
        delta_ll_mean=float(d.mean()),
        delta_ll_sd=float(d.std(ddof=1)),
        delta_ll_p50=float(np.median(d)),
        delta_ll_p05=float(np.quantile(d, 0.05)),
        delta_ll_p95=float(np.quantile(d, 0.95)),
        frac_scrm_r_better=float((d > 0).mean()),
        vuong_z=vuong_z,
        jeffreys_sum=float(J_items_arr.sum()) if J_items_arr.size else float("nan"),
        jeffreys_mean=float(J_items_arr.mean()) if J_items_arr.size else float("nan"),
        channel_corr_mean=float(np.mean(corrs)) if corrs else float("nan"),
        channel_angle_deg_mean=float(np.mean(angs)) if angs else float("nan"),
        r_perp_frac_mean=float(np.mean(resid)) if resid else float("nan"),
        design_corr_hr_mean=_design_corr_hr(sd),
    )
    person_df = pd.DataFrame(
        {
            "unit": unit,
            "person": np.arange(P),
            "ll_scrm_h": ll_a,
            "ll_scrm_r": ll_r,
            "delta_ll": d,
        }
    )
    extras = {
        "jeffreys_by_item": J_items_arr,
        "channel_corr": np.asarray(corrs, dtype=np.float64),
        "r_perp_frac": np.asarray(resid, dtype=np.float64),
    }
    return summary, person_df, extras


def plot_person_delta_hist(
    person_dfs: Dict[str, pd.DataFrame],
    out_path: Path,
) -> Path:
    import matplotlib.pyplot as plt

    units = list(person_dfs.keys())
    fig, axes = plt.subplots(1, len(units), figsize=(5.2 * len(units), 4.2), sharey=True)
    if len(units) == 1:
        axes = [axes]
    for ax, unit in zip(axes, units):
        d = person_dfs[unit]["delta_ll"].to_numpy()
        ax.hist(d, bins=40, color="#5b9bd5", edgecolor="white", linewidth=0.4, alpha=0.9)
        ax.axvline(0.0, color="#666666", ls="--", lw=1.0)
        ax.axvline(float(d.mean()), color="#c45911", ls="-", lw=1.4, label=f"mean={d.mean():.4f}")
        ax.set_title(f"{unit}: person Δℓ (SCRM-r−SCRM-h)")
        ax.set_xlabel("Δℓ_p")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(True, axis="y", alpha=0.25)
    axes[0].set_ylabel("Count")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def save_lik_geometry_bundle(
    summaries: List[LikGeometrySummary],
    person_dfs: Dict[str, pd.DataFrame],
    *,
    bundle_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    """Write under output/emp/lik_geometry/ and mirror summary to output/emp/emp_lik_geometry_summary.csv."""
    ensure_out_dirs()
    out_dir = Path(bundle_dir) if bundle_dir is not None else (OUT_EMP / "lik_geometry")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_df = pd.DataFrame([asdict(s) for s in summaries])
    summary_csv = out_dir / "summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    person_csv = out_dir / "person_delta.csv"
    pd.concat(person_dfs.values(), ignore_index=True).to_csv(person_csv, index=False)

    hist_png = plot_person_delta_hist(person_dfs, out_dir / "person_delta_hist.png")

    # mirror for build_scrm_r_summary DATA root
    mirror_csv = OUT_EMP / "emp_lik_geometry_summary.csv"
    summary_df.to_csv(mirror_csv, index=False)
    (mirror / "emp_lik_geometry_person_delta.csv").write_bytes(person_csv.read_bytes())

    for s in summaries:
        ud = unit_out_dir(s.unit) / "lik_geometry"
        ud.mkdir(parents=True, exist_ok=True)
        summary_df[summary_df.unit == s.unit].to_csv(ud / "summary.csv", index=False)
        person_dfs[s.unit].to_csv(ud / "person_delta.csv", index=False)

    meta = {
        "methods": [
            "1_person_delta_hist",
            "2_vuong_z",
            "3_jeffreys_model_model",
            "4_channel_R_perp_C",
            "5_path_fisher_optional",
        ],
        "delta_definition": "delta_ll = ll_SCRM-r - ll_SCRM-h (person or total)",
        "vuong_z": "mean(delta)/se(delta), rough non-nested closeness",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "dir": out_dir,
        "summary": summary_csv,
        "person": person_csv,
        "hist": hist_png,
        "mirror_summary": mirror_csv,
    }


def run_units(
    units: Sequence[str] = ("Unit1", "Unit2"),
    *,
    verbose: bool = False,
) -> Dict[str, Any]:
    from analysis.diagnostics.load_units import load_unit

    summaries: List[LikGeometrySummary] = []
    person_dfs: Dict[str, pd.DataFrame] = {}
    for unit in units:
        P, N, m, n, sd, ri = load_unit(unit)
        summary, person_df, _ = analyze_unit_lik_geometry(
            unit, P, N, m, n, sd, ri, verbose=verbose
        )
        summaries.append(summary)
        person_dfs[unit] = person_df
        print(
            f"{unit}: ΔLL={summary.delta_ll_total:.3f} "
            f"meanΔ={summary.delta_ll_mean:.4f} Vuong_z={summary.vuong_z:.2f} "
            f"J_sum={summary.jeffreys_sum:.3f} R_perp={summary.r_perp_frac_mean:.3f}",
            flush=True,
        )
    paths = save_lik_geometry_bundle(summaries, person_dfs)
    return {"summaries": summaries, "paths": paths}
