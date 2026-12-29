"""Yen's Q3 local-independence diagnostics for SCRM-r (s and r score channels).

For each person p and item j, residuals are
  d^{(s)}_{pj} = s_{pj} - E[s_j | γ̂_p, θ̂_p]
  d^{(r)}_{pj} = r_{pj} - E[r_j | γ̂_p, θ̂_p]
with (γ̂, θ̂) from SCRM-r EAP and expectations from the fitted softmax model.
Q3(j,k) is the Pearson correlation of residuals across persons.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from estimators.scrm_r.fit_ar import fit_scrm_r_ar
from estimators.scrm_r.fisher import item_probs
from paths import OUT_EMP, ensure_out_dirs

ScoreChannel = Literal["s", "r"]


@dataclass
class Q3Summary:
    unit: str
    score: str
    n_pairs: int
    mean_Q3: float
    median_Q3: float
    min_Q3: float
    max_Q3: float
    max_abs_Q3: float
    n_abs_ge_0_2: int
    n_abs_ge_0_3: int
    max_abs_Q3_star: float
    n_star_abs_ge_0_2: int


def q3_matrix(resid: np.ndarray) -> np.ndarray:
    """Pearson correlation matrix of person-level residual columns."""
    resid = np.asarray(resid, dtype=np.float64)
    if resid.ndim != 2:
        raise ValueError("resid must be 2-D (persons × items)")
    X = resid - resid.mean(axis=0, keepdims=True)
    sd = resid.std(axis=0, ddof=1)
    sd = np.where(sd < 1e-12, np.nan, sd)
    C = (X.T @ X) / max(resid.shape[0] - 1, 1)
    Q = C / np.outer(sd, sd)
    np.fill_diagonal(Q, 1.0)
    return Q


def _item_labels(n_items: int) -> List[str]:
    return [f"I{i}" for i in range(1, n_items + 1)]


def scrm_r_score_residuals(
    response_index: np.ndarray,
    specs: Sequence,
    params: Sequence[np.ndarray],
    gamma: np.ndarray,
    theta: np.ndarray,
    *,
    channel: ScoreChannel,
) -> np.ndarray:
    """Person × item residual matrix for score channel s or r."""
    P, N = response_index.shape
    gamma = np.asarray(gamma, dtype=np.float64).ravel()
    theta = np.asarray(theta, dtype=np.float64).ravel()
    resid = np.zeros((P, N), dtype=np.float64)
    for j, (sp, beta) in enumerate(zip(specs, params)):
        idx = response_index[:, j].astype(np.int64)
        vals = (sp.s_vals if channel == "s" else sp.r_vals).astype(np.float64)
        obs = vals[idx]
        expected = item_probs(sp, beta, gamma, theta) @ vals
        resid[:, j] = obs - expected
    return resid


def summarize_q3(
    Q: np.ndarray,
    unit: str,
    score: ScoreChannel,
    *,
    thresh: float = 0.2,
) -> Tuple[Q3Summary, pd.DataFrame]:
    """Upper-triangle pair table and summary statistics for one Q3 matrix."""
    n_items = Q.shape[0]
    iu = np.triu_indices(n_items, k=1)
    vals = Q[iu]
    vals = vals[np.isfinite(vals)]
    mean_v = float(vals.mean()) if vals.size else float("nan")

    rows: List[Dict[str, Any]] = []
    for a, b, v in zip(iu[0] + 1, iu[1] + 1, Q[iu]):
        if not np.isfinite(v):
            continue
        v = float(v)
        v_star = float(v - mean_v)
        rows.append(
            {
                "unit": unit,
                "score": score,
                "item_i": int(a),
                "item_j": int(b),
                "Q3": v,
                "Q3_star": v_star,
                "flag_abs02": abs(v) >= thresh,
                "flag_star02": abs(v_star) >= thresh,
            }
        )
    pairs = pd.DataFrame(rows)
    q3star = vals - mean_v if vals.size else np.array([], dtype=np.float64)
    summary = Q3Summary(
        unit=unit,
        score=score,
        n_pairs=int(vals.size),
        mean_Q3=mean_v,
        median_Q3=float(np.median(vals)) if vals.size else float("nan"),
        min_Q3=float(vals.min()) if vals.size else float("nan"),
        max_Q3=float(vals.max()) if vals.size else float("nan"),
        max_abs_Q3=float(np.max(np.abs(vals))) if vals.size else float("nan"),
        n_abs_ge_0_2=int(np.sum(np.abs(vals) >= thresh)) if vals.size else 0,
        n_abs_ge_0_3=int(np.sum(np.abs(vals) >= 0.3)) if vals.size else 0,
        max_abs_Q3_star=float(np.max(np.abs(q3star))) if q3star.size else float("nan"),
        n_star_abs_ge_0_2=int(np.sum(np.abs(q3star) >= thresh)) if q3star.size else 0,
    )
    return summary, pairs


def analyze_unit_q3(
    unit: str,
    P: int,
    N: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence,
    response_index: np.ndarray,
    *,
    verbose: bool = False,
    fit: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Q3Summary], Dict[ScoreChannel, pd.DataFrame], Dict[ScoreChannel, pd.DataFrame]]:
    """Fit SCRM-r (unless fit provided) and compute Q3 on s and r residuals."""
    if fit is None:
        fit = fit_scrm_r_ar(
            P, N, m_design, n_design, state_design, response_index, verbose=verbose
        )
    specs = fit["specs"]
    params = fit["params"]
    gamma = np.asarray(fit["theta_s"], dtype=np.float64).ravel()
    theta = np.asarray(fit["theta_h"], dtype=np.float64).ravel()

    summaries: List[Q3Summary] = []
    matrices: Dict[ScoreChannel, pd.DataFrame] = {}
    pairs_by_channel: Dict[ScoreChannel, pd.DataFrame] = {}
    labels = _item_labels(N)

    for channel in ("s", "r"):
        resid = scrm_r_score_residuals(
            response_index, specs, params, gamma, theta, channel=channel
        )
        Q = q3_matrix(resid)
        matrices[channel] = pd.DataFrame(Q, index=labels, columns=labels)
        summary, pairs = summarize_q3(Q, unit, channel)
        summaries.append(summary)
        pairs_by_channel[channel] = pairs
        if verbose:
            print(
                f"{unit} Q3({channel}): max|Q3|={summary.max_abs_Q3:.4f} "
                f"n>=0.2={summary.n_abs_ge_0_2}",
                flush=True,
            )

    return summaries, matrices, pairs_by_channel


def save_q3_bundle(
    summaries: Sequence[Q3Summary],
    matrices: Dict[str, Dict[ScoreChannel, pd.DataFrame]],
    pairs: Dict[str, Dict[ScoreChannel, pd.DataFrame]],
    *,
    out_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    """Write per-unit matrices and pooled summary/pair tables."""
    ensure_out_dirs()
    out_dir = Path(out_dir) if out_dir is not None else (OUT_EMP / "scrm_r_q3")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_pairs: List[pd.DataFrame] = []
    for unit, mats in matrices.items():
        for channel, mat in mats.items():
            mat.to_csv(out_dir / f"{unit}_Q3_{channel}.csv")
            all_pairs.append(pairs[unit][channel])

    summary_df = pd.DataFrame([asdict(s) for s in summaries])
    summary_csv = out_dir / "q3_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    pairs_df = pd.concat(all_pairs, ignore_index=True) if all_pairs else pd.DataFrame()
    pairs_csv = out_dir / "q3_pairs_all.csv"
    pairs_df.to_csv(pairs_csv, index=False)

    return {
        "dir": out_dir,
        "summary": summary_csv,
        "pairs": pairs_csv,
    }


def run_units(
    units: Sequence[str] = ("Unit1", "Unit2"),
    *,
    verbose: bool = False,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    from analysis.diagnostics.load_units import load_unit

    all_summaries: List[Q3Summary] = []
    all_matrices: Dict[str, Dict[ScoreChannel, pd.DataFrame]] = {}
    all_pairs: Dict[str, Dict[ScoreChannel, pd.DataFrame]] = {}

    for unit in units:
        P, N, m, n, sd, ri = load_unit(unit)
        summaries, matrices, pairs = analyze_unit_q3(
            unit, P, N, m, n, sd, ri, verbose=verbose
        )
        all_summaries.extend(summaries)
        all_matrices[unit] = matrices
        all_pairs[unit] = pairs

    paths = save_q3_bundle(all_summaries, all_matrices, all_pairs, out_dir=out_dir)
    return {
        "summaries": all_summaries,
        "matrices": all_matrices,
        "pairs": all_pairs,
        "paths": paths,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    from dataclasses import asdict

    ap = argparse.ArgumentParser(description="Yen Q3 local-independence diagnostics for SCRM-r")
    ap.add_argument("--unit", nargs="+", default=["Unit1", "Unit2"])
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    out = run_units(args.unit, verbose=args.verbose, out_dir=args.out_dir)
    print(json.dumps([asdict(s) for s in out["summaries"]], indent=2), flush=True)
    print(f"wrote {out['paths']['summary']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
