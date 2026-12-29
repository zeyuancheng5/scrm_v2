"""Multi-start EM diagnostic for SCRM-h / SCRM-r (local-opt / ridge probe).

Public entry points
-------------------
- ``run_multistart_diag`` — default + random restarts + SCRM-h→SCRM-r warm starts
- ``plot_multistart_ll`` — strip / scatter of LogLik across starts
- ``save_multistart_bundle`` — CSV + PNG under ``output/emp/<unit>/multistart/``
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression

from estimators.scrm_h.fit_ar import fit_scrm_h
from estimators.scrm_h.models_ar import SCRM_hSpec, make_scrm_h_specs
from estimators.scrm_r.fit_ar import fit_scrm_r_ar
from estimators.scrm_r.models_ar import SCRM_rSpec, make_scrm_r_specs
from estimators.scrm_r.reparam_ar import embed_monotone_sumzero, sample_increments
from paths import unit_out_dir


@dataclass
class StartResult:
    model: str
    start_kind: str
    start_id: str
    loglik: float
    neg2ll: float
    stop_reason: str
    n_iter: int
    converged: bool
    last_param_change: float
    last_nll_rate: float
    delta_ll_vs_scrm_h_default: float = float("nan")
    delta_ll_vs_scrm_r_default: float = float("nan")


@dataclass
class MultistartDiag:
    unit: str
    P: int
    N: int
    seed: int
    n_random_scrm_r: int
    n_random_scrm_h: int
    results: List[StartResult] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(r) for r in self.results])


def _row_from_fit(
    model: str,
    start_kind: str,
    start_id: str,
    out: Dict[str, Any],
) -> StartResult:
    mf = out["modelfit"]
    return StartResult(
        model=model,
        start_kind=start_kind,
        start_id=start_id,
        loglik=float(mf["LogLik"]),
        neg2ll=float(mf["-2LL"]),
        stop_reason=str(mf.get("stop_reason", "")),
        n_iter=int(mf.get("n_iter", -1)),
        converged=bool(mf.get("converged", False)),
        last_param_change=float(mf.get("last_param_change", float("nan"))),
        last_nll_rate=float(mf.get("last_nll_rate", float("nan"))),
    )


def _random_scrm_r_params(
    specs: Sequence[SCRM_rSpec],
    response_index: np.ndarray,
    rng: np.random.Generator,
    *,
    kickoff: float = 0.01,
    delta_lo: float = 0.1,
    delta_hi: float = 2.0,
) -> List[np.ndarray]:
    params: List[np.ndarray] = []
    for i, sp in enumerate(specs):
        beta = sp.init_param(response_index[:, i], kickoff)
        if sp.n_a >= 2:
            beta[sp.A_slice] = embed_monotone_sumzero(
                sample_increments(rng, sp.n_a - 1, delta_lo, delta_hi)
            )
        if sp.n_r >= 2:
            beta[sp.R_slice] = embed_monotone_sumzero(
                sample_increments(rng, sp.n_r - 1, delta_lo, delta_hi)
            )
        params.append(beta)
    return params


def _random_scrm_h_params(
    specs: Sequence[SCRM_hSpec],
    response_index: np.ndarray,
    rng: np.random.Generator,
    *,
    kickoff: float = 0.01,
    delta_lo: float = 0.1,
    delta_hi: float = 2.0,
) -> List[np.ndarray]:
    params: List[np.ndarray] = []
    for i, sp in enumerate(specs):
        beta = sp.init_param(response_index[:, i], kickoff)
        if sp.n_a >= 2:
            beta[sp.A_slice] = embed_monotone_sumzero(
                sample_increments(rng, sp.n_a - 1, delta_lo, delta_hi)
            )
        if sp.n_c >= 2:
            beta[sp.C_slice] = embed_monotone_sumzero(
                sample_increments(rng, sp.n_c - 1, delta_lo, delta_hi)
            )
        params.append(beta)
    return params


def _project_levels_monotone_sumzero(y: np.ndarray) -> np.ndarray:
    """Isotonic ↑ then center → feasible monotone sum-zero channel."""
    y = np.asarray(y, dtype=np.float64).ravel()
    if y.size == 0:
        return y.copy()
    if y.size == 1:
        return np.zeros(1, dtype=np.float64)
    mono = np.asarray(isotonic_regression(y, increasing=True).x, dtype=np.float64)
    return mono - float(mono.mean())


def project_C_onto_R(spec_a: SCRM_hSpec, beta_a: np.ndarray, spec_r: SCRM_rSpec) -> np.ndarray:
    """
    Map fitted C_h onto R_r by averaging C at states that share each r,
    then projecting to monotone sum-zero.
    """
    C = np.asarray(beta_a[spec_a.C_slice], dtype=np.float64)
    targets = np.zeros(spec_r.n_r, dtype=np.float64)
    for k, rv in enumerate(spec_r.r_levels):
        mask = spec_r.r_vals == int(rv)
        if not np.any(mask):
            continue
        hs = spec_r.h_vals[mask]
        targets[k] = float(np.mean(C[hs]))
    return _project_levels_monotone_sumzero(targets)


def init_scrm_r_from_scrm_h(
    specs_r: Sequence[SCRM_rSpec],
    specs_a: Sequence[SCRM_hSpec],
    params_a: Sequence[np.ndarray],
    response_index: np.ndarray,
    *,
    mode: str = "bA_RfromC",
    flip_R: bool = False,
    kickoff: float = 0.01,
) -> List[np.ndarray]:
    """
    Warm-start SCRM-r from a fitted SCRM-h solution.

    modes
    -----
    - ``bA_RfromC``: copy b, A; set R ← project(C→R)
    - ``b_only``: copy b; default A/R cold increments
    - ``bA_Rdefault``: copy b, A; default R cold increments
    """
    if len(specs_r) != len(specs_a) or len(params_a) != len(specs_a):
        raise ValueError("SCRM-h / SCRM-r item counts must match")
    out: List[np.ndarray] = []
    for i, (sp_r, sp_a, pa) in enumerate(zip(specs_r, specs_a, params_a)):
        if sp_r.S != sp_a.S or sp_r.n != sp_a.n:
            raise ValueError(f"item {i}: incompatible (S,n) between SCRM-h and SCRM-r")
        beta = sp_r.init_param(response_index[:, i], kickoff)
        pa = np.asarray(pa, dtype=np.float64)
        if mode in {"bA_RfromC", "bA_Rdefault", "b_only"}:
            beta[sp_r.b_slice] = pa[sp_a.b_slice]
        if mode in {"bA_RfromC", "bA_Rdefault"}:
            beta[sp_r.A_slice] = pa[sp_a.A_slice]
        if mode == "bA_RfromC" and sp_r.n_r >= 1:
            R = project_C_onto_R(sp_a, pa, sp_r)
            if flip_R:
                R = -R
            beta[sp_r.R_slice] = R
        out.append(beta)
    return out


def run_multistart_diag(
    unit: str,
    P: int,
    N: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence,
    response_index: np.ndarray,
    *,
    n_random_scrm_r: int = 8,
    n_random_scrm_h: int = 5,
    seed: int = 20260729,
    verbose: bool = False,
) -> MultistartDiag:
    """
    Fit default SCRM-h/SCRM-r, random A/R (or A/C) restarts, and SCRM-h→SCRM-r warm starts.
    """
    m = list(m_design)
    n = list(n_design)
    sd = list(state_design)
    ri = np.asarray(response_index, dtype=np.int64, order="C")
    rng = np.random.default_rng(int(seed))
    specs_r = make_scrm_r_specs(m, n, sd)
    specs_a = make_scrm_h_specs(m, n, sd)

    results: List[StartResult] = []

    out_r0 = fit_scrm_r_ar(P, N, m, n, sd, ri, verbose=verbose)
    out_a0 = fit_scrm_h(P, N, m, n, sd, ri, verbose=verbose)
    results.append(_row_from_fit("SCRM-r", "default", "default", out_r0))
    results.append(_row_from_fit("SCRM-h", "default", "default", out_a0))

    ll_a0 = float(out_a0["modelfit"]["LogLik"])
    ll_r0 = float(out_r0["modelfit"]["LogLik"])

    for s in range(int(n_random_scrm_r)):
        params = _random_scrm_r_params(specs_r, ri, rng)
        out = fit_scrm_r_ar(P, N, m, n, sd, ri, params_init=params, verbose=verbose)
        results.append(_row_from_fit("SCRM-r", "random", f"rand{s}", out))

    for s in range(int(n_random_scrm_h)):
        params = _random_scrm_h_params(specs_a, ri, rng)
        out = fit_scrm_h(P, N, m, n, sd, ri, params_init=params, verbose=verbose)
        results.append(_row_from_fit("SCRM-h", "random", f"rand{s}", out))

    warm_specs = [
        ("warm_bA_RfromC", "bA_RfromC", False),
        ("warm_bA_RfromC_flip", "bA_RfromC", True),
        ("warm_bA_Rdefault", "bA_Rdefault", False),
        ("warm_b_only", "b_only", False),
    ]
    for start_id, mode, flip in warm_specs:
        params = init_scrm_r_from_scrm_h(
            specs_r,
            specs_a,
            out_a0["params"],
            ri,
            mode=mode,
            flip_R=flip,
        )
        out = fit_scrm_r_ar(P, N, m, n, sd, ri, params_init=params, verbose=verbose)
        results.append(_row_from_fit("SCRM-r", "warm_from_SCRM-h", start_id, out))

    for r in results:
        r.delta_ll_vs_scrm_h_default = r.loglik - ll_a0
        r.delta_ll_vs_scrm_r_default = r.loglik - ll_r0

    df = pd.DataFrame([asdict(r) for r in results])
    best_r = float(df.loc[df["model"] == "SCRM-r", "loglik"].max())
    best_a = float(df.loc[df["model"] == "SCRM-h", "loglik"].max())
    warm = df[df["start_kind"] == "warm_from_SCRM-h"]
    best_warm = float(warm["loglik"].max()) if len(warm) else float("nan")
    best_warm_id = (
        str(warm.loc[warm["loglik"].idxmax(), "start_id"]) if len(warm) else ""
    )

    summary = {
        "unit": unit,
        "P": int(P),
        "N": int(N),
        "scrm_h_default_ll": ll_a0,
        "scrm_r_default_ll": ll_r0,
        "scrm_h_best_ll": best_a,
        "scrm_r_best_ll": best_r,
        "scrm_r_best_warm_ll": best_warm,
        "scrm_r_best_warm_id": best_warm_id,
        "delta_default_ll_SCRM-h_minus_SCRM-r": ll_a0 - ll_r0,
        "warm_beats_scrm_r_default": bool(best_warm > ll_r0 + 1e-8),
        "warm_beats_scrm_h_default": bool(best_warm > ll_a0 + 1e-8),
        "scrm_r_random_max_ll": float(
            df.loc[(df.model == "SCRM-r") & (df.start_kind == "random"), "loglik"].max()
        )
        if n_random_scrm_r
        else float("nan"),
        "scrm_h_random_max_ll": float(
            df.loc[(df.model == "SCRM-h") & (df.start_kind == "random"), "loglik"].max()
        )
        if n_random_scrm_h
        else float("nan"),
    }
    return MultistartDiag(
        unit=unit,
        P=int(P),
        N=int(N),
        seed=int(seed),
        n_random_scrm_r=int(n_random_scrm_r),
        n_random_scrm_h=int(n_random_scrm_h),
        results=results,
        summary=summary,
    )


def plot_multistart_ll(
    diag: MultistartDiag,
    out_path: Path,
    *,
    title: Optional[str] = None,
) -> Path:
    """
    Two-panel strip chart of LogLik by start.

    Left = full range (shows bad SCRM-h basins); right = zoom near defaults.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    df = diag.to_frame().copy()
    kind_order = ["default", "random", "warm_from_SCRM-h"]
    kind_x = {k: i for i, k in enumerate(kind_order)}
    colors = {
        ("SCRM-h", "default"): "#1f4e79",
        ("SCRM-h", "random"): "#5b9bd5",
        ("SCRM-r", "default"): "#c45911",
        ("SCRM-r", "random"): "#ed7d31",
        ("SCRM-r", "warm_from_SCRM-h"): "#70ad47",
    }
    ll_a = float(diag.summary["scrm_h_default_ll"])
    ll_r = float(diag.summary["scrm_r_default_ll"])

    def _scatter(ax) -> None:
        rng_jit = np.random.default_rng(0)
        for _, row in df.iterrows():
            x0 = kind_x.get(str(row["start_kind"]), 3)
            jitter = float(rng_jit.uniform(-0.12, 0.12))
            offset = -0.18 if row["model"] == "SCRM-h" else 0.18
            c = colors.get((row["model"], row["start_kind"]), "#666666")
            marker = (
                "D"
                if row["start_kind"] == "default"
                else ("^" if row["start_kind"] == "warm_from_SCRM-h" else "o")
            )
            size = 70 if row["start_kind"] == "default" else 42
            ax.scatter(
                x0 + offset + jitter,
                row["loglik"],
                c=c,
                marker=marker,
                s=size,
                zorder=3,
                edgecolors="white",
                linewidths=0.6,
            )
        ax.axhline(ll_a, color="#1f4e79", ls="--", lw=1.2, alpha=0.85)
        ax.axhline(ll_r, color="#c45911", ls="--", lw=1.2, alpha=0.85)
        ax.set_xticks(range(len(kind_order)))
        ax.set_xticklabels(["default", "random", "warm from SCRM-h"])
        ax.grid(True, axis="y", alpha=0.25)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 5.0), sharex=True)
    _scatter(ax0)
    _scatter(ax1)
    ax0.set_ylabel("Log-likelihood (higher = better)")
    ax0.set_title("Full range")
    ax1.set_title("Zoom near defaults")
    # zoom: include all SCRM_r + SCRM_h default, pad a little
    near = df.loc[
        (df["model"] == "SCRM-r") | ((df["model"] == "SCRM-h") & (df["start_kind"] == "default")),
        "loglik",
    ]
    y0, y1 = float(near.min()), float(near.max())
    pad = max(0.15, 0.15 * (y1 - y0 + 1e-9))
    ax1.set_ylim(y0 - pad, y1 + pad)
    handles = [
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#1f4e79", markersize=8, label="SCRM-h default"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#5b9bd5", markersize=7, label="SCRM-h random"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#c45911", markersize=8, label="SCRM-r default"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#ed7d31", markersize=7, label="SCRM-r random"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#70ad47", markersize=8, label="SCRM-r ← SCRM-h warm"),
        Line2D([0], [0], color="#1f4e79", ls="--", lw=1.2, label=f"SCRM-h default ({ll_a:.3f})"),
        Line2D([0], [0], color="#c45911", ls="--", lw=1.2, label=f"SCRM-r default ({ll_r:.3f})"),
    ]
    ax1.legend(handles=handles, loc="lower right", fontsize=7.5, frameon=False)
    fig.suptitle(title or f"{diag.unit}: multi-start EM LogLik (SCRM-h vs SCRM-r)", y=1.02)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_multistart_delta(
    diag: MultistartDiag,
    out_path: Path,
    *,
    title: Optional[str] = None,
) -> Path:
    """Bar chart: ΔLL vs SCRM-h default for every SCRM-r start (incl. warm)."""
    import matplotlib.pyplot as plt

    df = diag.to_frame()
    sub = df[df["model"] == "SCRM-r"].copy().sort_values("loglik", ascending=True)
    labels = (sub["start_kind"] + ":" + sub["start_id"]).tolist()
    deltas = sub["delta_ll_vs_scrm_h_default"].to_numpy()
    colors = []
    for k in sub["start_kind"]:
        if k == "default":
            colors.append("#c45911")
        elif k == "warm_from_SCRM-h":
            colors.append("#70ad47")
        else:
            colors.append("#ed7d31")

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    ax.barh(range(len(labels)), deltas, color=colors, height=0.72)
    ax.axvline(0.0, color="#1f4e79", ls="--", lw=1.2, label="SCRM-h default (Δ=0)")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Δ LogLik vs SCRM-h default (positive ⇒ beats SCRM-h)")
    ax.set_title(title or f"{diag.unit}: SCRM-r starts vs SCRM-h default")
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def save_multistart_bundle(
    diag: MultistartDiag,
    *,
    base: Optional[Path] = None,
) -> Dict[str, Path]:
    """Write CSV + PNG under ``output/emp/<unit>/multistart/``."""
    out_dir = unit_out_dir(diag.unit, base) / "multistart"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "starts.csv"
    summary_path = out_dir / "summary.json"
    strip_path = out_dir / "ll_by_start.png"
    delta_path = out_dir / "scrm_r_delta_vs_scrm_h.png"

    diag.to_frame().to_csv(csv_path, index=False)
    import json

    summary_path.write_text(json.dumps(diag.summary, indent=2), encoding="utf-8")
    plot_multistart_ll(diag, strip_path)
    plot_multistart_delta(diag, delta_path)
    return {
        "dir": out_dir,
        "csv": csv_path,
        "summary": summary_path,
        "ll_strip": strip_path,
        "delta_bar": delta_path,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    import sys

    from analysis.diagnostics.load_units import load_unit

    ap = argparse.ArgumentParser(description="Multi-start EM diagnostic for empirical units")
    ap.add_argument("--unit", nargs="+", default=["Unit1"])
    ap.add_argument("--n-random-scrm_r", type=int, default=8)
    ap.add_argument("--n-random-scrm_h", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20260729)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    for unit in args.unit:
        P, N, m, n, sd, ri = load_unit(unit)
        print(f"=== {unit} P={P} N={N} ===", flush=True)
        diag = run_multistart_diag(
            unit,
            P,
            N,
            m,
            n,
            sd,
            ri,
            n_random_scrm_r=args.n_random_scrm_r,
            n_random_scrm_h=args.n_random_scrm_h,
            seed=args.seed,
            verbose=args.verbose,
        )
        paths = save_multistart_bundle(diag)
        print(json.dumps(diag.summary, indent=2), flush=True)
        print(f"wrote {paths['csv']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
