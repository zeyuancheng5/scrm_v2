"""Fit SCRM-r / SCRM-h / NRM / GPCM under one API; R script lives in scrm_linked/r/."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from estimators.scrm_r.fit import fit_scrm_r, scrm_r_params_gap_init, project_rho_nonneg
from estimators.scrm_r.fit_ar import fit_scrm_r_ar
from estimators.scrm_r.fit_tree import fit_scrm_r_tree
from estimators.scrm_h.fit_ar import fit_scrm_h as fit_scrm_h_ar
from estimators.scrm_r.models import make_scrm_r_specs
from paths import R_SCRIPT, ensure_repo_on_path
from analysis.protocol.metrics import ic_row
from sim.score_trad import build_score_matrix

ensure_repo_on_path()


def fit_scrm_r_rho_warm(
    P: int,
    N: int,
    m_design,
    n_design,
    state_design,
    response_index: np.ndarray,
    verbose: bool = False,
    *,
    coarse_to_fine: bool = False,
    accelerate: str = "none",
    free_init: str = "gap_coarse",
    K_fine: int = 21,
    max_iter_single: int = 50,
) -> Dict:
    """
    SCRM-r with ρ≥0: free fit → project ρ≥0 → constrained refit.

    By default the constrained refit uses single-stage K=21 (``coarse_to_fine=False``);
    the preceding free warm fit always uses coarse→fine for a stable init unless
    ``free_init='gap_single'`` (gap init, constrained single-stage only).

    ``free_init``:
      - ``gap_coarse`` (default): nonzero a/ρ gaps + coarse→fine free warm
      - ``coarse``: cold b + coarse→fine free warm
      - ``gap_single``: gap init projected to ρ≥0, skip free warm, single K=21

    Set ``accelerate='none'`` (default) for plain EM; ``ramsay`` is optional but disabled in simulation protocol.
    """
    free_init = str(free_init).strip().lower()
    if free_init not in {"coarse", "gap_coarse", "gap_single"}:
        raise ValueError(
            f"free_init={free_init!r}; use coarse, gap_coarse, or gap_single"
        )
    fit_kw = dict(
        verbose=verbose,
        accelerate=accelerate,
        K_fine=K_fine,
        max_iter_single=max_iter_single,
    )
    response_index = np.asarray(response_index, dtype=np.int64)
    specs_free = make_scrm_r_specs(m_design, n_design, state_design, rho_nonneg=False)
    gap_init = scrm_r_params_gap_init(specs_free, response_index)

    if free_init == "gap_single":
        init_c = project_rho_nonneg(gap_init, specs_free)
        out = fit_scrm_r(
            P,
            N,
            m_design,
            n_design,
            state_design,
            response_index,
            rho_nonneg=True,
            params_init=init_c,
            coarse_to_fine=False,
            **fit_kw,
        )
        out.setdefault("technical", {})["free_init"] = free_init
        return {
            "label": "SCRM-r_rho",
            "gamma": np.asarray(out["theta_s"], dtype=np.float64),
            "theta": np.asarray(out["theta_h"], dtype=np.float64),
            "params": out["params"],
            "specs": out["specs"],
            "modelfit": dict(out["modelfit"]),
            "technical": out.get("technical", {}),
            "raw": out,
        }

    free_params_init = gap_init if free_init == "gap_coarse" else None
    free = fit_scrm_r(
        P, N, m_design, n_design, state_design, response_index,
        rho_nonneg=False,
        coarse_to_fine=True,
        params_init=free_params_init,
        **fit_kw,
    )
    out = fit_scrm_r(
        P,
        N,
        m_design,
        n_design,
        state_design,
        response_index,
        rho_nonneg=True,
        params_init=project_rho_nonneg(free["params"], free["specs"]),
        coarse_to_fine=coarse_to_fine,
        **fit_kw,
    )
    tech = dict(out.get("technical", {}))
    tech["free_init"] = free_init
    tech["free_ll"] = float(free["modelfit"]["LogLik"])
    return {
        "label": "SCRM-r_rho",
        "gamma": np.asarray(out["theta_s"], dtype=np.float64),
        "theta": np.asarray(out["theta_h"], dtype=np.float64),
        "params": out["params"],
        "specs": out["specs"],
        "modelfit": dict(out["modelfit"]),
        "technical": tech,
        "raw": out,
    }


def fit_scrm_r_protocol(
    P: int,
    N: int,
    m_design,
    n_design,
    state_design,
    response_index: np.ndarray,
    verbose: bool = False,
) -> Dict:
    out = fit_scrm_r_ar(
        P,
        N,
        m_design,
        n_design,
        state_design,
        response_index,
        verbose=verbose,
        K_coarse=11,
        K_fine=31,
        coarse_to_fine=True,
        max_iter_coarse=30,
        max_iter_fine=500,
        protect_coarse=30,
        stable_iter=1,
        stable_min_hits=1,
        require_both_criteria=False,
        parameter_change_only=True,
    )
    return {
        "label": "SCRM-r",
        "gamma": np.asarray(out["theta_s"], dtype=np.float64),
        "theta": np.asarray(out["theta_h"], dtype=np.float64),
        "params": out["params"],
        "specs": out["specs"],
        "modelfit": dict(out["modelfit"]),
        "technical": out.get("technical", {}),
        "raw": out,
    }


def fit_scrm_r_tree_protocol(
    P: int,
    N: int,
    m_design,
    n_design,
    state_design,
    response_index: np.ndarray,
    verbose: bool = False,
    ar_init: Optional[Dict] = None,
) -> Dict:
    out = fit_scrm_r_tree(
        P,
        N,
        m_design,
        n_design,
        state_design,
        response_index,
        verbose=verbose,
        ar_init=ar_init,
    )
    return {
        "label": "SCRM-rTree",
        "gamma": np.asarray(out["theta_s"], dtype=np.float64),
        "theta": np.asarray(out["theta_h"], dtype=np.float64),
        "params": out["params"],
        "specs": out["specs"],
        "modelfit": dict(out["modelfit"]),
        "technical": out.get("technical", {}),
        "raw": out,
    }


def fit_scrm_h_protocol(
    P: int,
    N: int,
    m_design,
    n_design,
    state_design,
    response_index: np.ndarray,
    verbose: bool = False,
) -> Dict:
    out = fit_scrm_h_ar(
        P,
        N,
        m_design,
        n_design,
        state_design,
        response_index,
        verbose=verbose,
        K_coarse=11,
        K_fine=31,
        coarse_to_fine=True,
        max_iter_coarse=30,
        max_iter_fine=500,
        protect_coarse=30,
        stable_iter=1,
        stable_min_hits=1,
        require_both_criteria=False,
        parameter_change_only=True,
    )
    return {
        "label": "SCRM-h",
        "gamma": np.asarray(out["theta_s"], dtype=np.float64),
        "theta": np.asarray(out["theta_h"], dtype=np.float64),
        "params": out["params"],
        "specs": out["specs"],
        "modelfit": dict(out["modelfit"]),
        "technical": out.get("technical", {}),
        "raw": out,
    }


def fit_scrm_r_free(
    P: int,
    N: int,
    m_design,
    n_design,
    state_design,
    response_index: np.ndarray,
    verbose: bool = False,
) -> Dict:
    out = fit_scrm_r(P, N, m_design, n_design, state_design, response_index, verbose=verbose)
    return {
        "label": "SCRM-r_free",
        "gamma": np.asarray(out["theta_s"], dtype=np.float64),
        "theta": np.asarray(out["theta_h"], dtype=np.float64),
        "params": out["params"],
        "specs": out["specs"],
        "modelfit": dict(out["modelfit"]),
        "technical": out.get("technical", {}),
        "raw": out,
    }


def _l2_params_init(
    specs,
    response_index: np.ndarray,
    *,
    kickoff_point: float = 0.01,
    a_gap: float = 0.5,
    c_gap: float = 0.5,
    rng: np.random.Generator | None = None,
) -> list:
    """
    Frequency-based b; non-zero ladder gaps on a[1:], c[1:].

    a=c=0 cold start collapses into a bad local mode ~15% of the time.
    Fixed gaps (default 0.5) avoid that basin in one start — much cheaper
    than multi-start. If rng is given, gaps are drawn U(0.3, 1.0) instead.
    """
    params = []
    for i, sp in enumerate(specs):
        beta = sp.init_param(response_index[:, i], kickoff_point)
        a = np.asarray(beta[sp.a_slice], dtype=np.float64).copy()
        c = np.asarray(beta[sp.c_slice], dtype=np.float64).copy()
        if a.size > 1:
            a[0] = 0.0
            a[1:] = (
                rng.uniform(0.3, 1.0, size=a.size - 1)
                if rng is not None
                else float(a_gap)
            )
        if c.size > 1:
            c[0] = 0.0
            c[1:] = (
                rng.uniform(0.3, 1.0, size=c.size - 1)
                if rng is not None
                else float(c_gap)
            )
        beta[sp.a_slice] = a
        beta[sp.c_slice] = c
        params.append(beta)
    return params


def project_l2_c_nonneg(params, specs) -> list:
    """Clip free c gaps to ≥0 (anchors c0 stay 0)."""
    out = []
    for beta, sp in zip(params, specs):
        b = np.asarray(beta, dtype=np.float64).copy()
        c = b[sp.c_slice]
        if c.size > 1:
            c = c.copy()
            c[0] = 0.0
            c[1:] = np.maximum(c[1:], 0.0)
            b[sp.c_slice] = c
        out.append(b)
    return out


def fit_scrm_h_add(
    P: int,
    N: int,
    m_design,
    n_design,
    state_design,
    response_index: np.ndarray,
    verbose: bool = False,
    K: int = 21,
    max_iter: int = 200,
    seed: int = 0,
    a_gap: float = 0.5,
    c_gap: float = 0.5,
    rescue_early: bool = True,
    early_iter_max: int = 15,
    c_nonneg: bool = True,
    accelerate: str = "none",
    accel_min_iter: int = 15,
) -> Dict:
    """
    Fit SCRM-h (Add): nonzero gap init; by default c_nonneg so C_h is nondecreasing in h.

    Parallel to SCRM-r ρ≥0: free fit → project c≥0 → constrained refit when c_nonneg.
    ``accelerate``: ``none`` (default) or ``ramsay`` (not used in S1–S6).
    """
    from estimators.scrm_h import fit_mml_em
    from estimators.scrm_h.models import make_item_specs

    response_index = np.asarray(response_index, dtype=np.int64)
    rng = np.random.default_rng(int(seed))

    def _run(c_nn: bool, params_init, tag: str):
        specs = make_item_specs(
            "SCRM-h", m_design, n_design, state_design, c_nonneg=c_nn
        )
        if params_init is not None and c_nn:
            params_init = project_l2_c_nonneg(params_init, specs)
        out = fit_mml_em(
            P,
            N,
            m_design,
            n_design,
            state_design,
            response_index,
            model="SCRM-h",
            specs=specs,
            params_init=params_init,
            K=K,
            est_cov=False,
            cov_init=0.0,
            max_iter=max_iter,
            protect_iter=10,
            verbose=verbose,
            mstep_maxiter=15,
            c_nonneg=c_nn,
            accelerate=accelerate,
            accel_min_iter=accel_min_iter,
        )
        row = {
            "tag": tag,
            "LogLik": float(out["modelfit"]["LogLik"]),
            "converged": bool(out["modelfit"].get("converged", False)),
            "stop_reason": out["modelfit"].get("stop_reason", ""),
            "n_iter": int(out["modelfit"].get("n_iter", out["technical"].get("itertime", -1))),
            "c_nonneg": bool(c_nn),
        }
        if verbose:
            print(
                f"[fit_scrm_h] {tag} LL={row['LogLik']:.3f} "
                f"stop={row['stop_reason']} iters={row['n_iter']}",
                flush=True,
            )
        return out, row

    # Stage A: free (or already constrained) with fixed positive gaps
    specs0 = make_item_specs("SCRM-h", m_design, n_design, state_design, c_nonneg=False)
    init0 = _l2_params_init(specs0, response_index, a_gap=a_gap, c_gap=c_gap, rng=None)
    if c_nonneg:
        free, row_free = _run(False, init0, "free_gap_fixed")
        init_c = project_l2_c_nonneg(free["params"], free["specs"])
        best, row0 = _run(True, init_c, "c_nonneg_warm")
        start_rows = [row_free, row0]
    else:
        best, row0 = _run(False, init0, "gap_fixed")
        start_rows = [row0]

    if rescue_early and row0["n_iter"] <= int(early_iter_max):
        init1 = _l2_params_init(specs0, response_index, rng=rng)
        if c_nonneg:
            free1, row_f1 = _run(False, init1, "free_gap_random_rescue")
            init1c = project_l2_c_nonneg(free1["params"], free1["specs"])
            alt, row1 = _run(True, init1c, "c_nonneg_rescue")
            start_rows.extend([row_f1, row1])
        else:
            alt, row1 = _run(False, init1, "gap_random_rescue")
            start_rows.append(row1)
        if row1["LogLik"] > float(best["modelfit"]["LogLik"]):
            best = alt

    mf = dict(best["modelfit"])
    mf["n_starts"] = len(start_rows)
    mf["best_start"] = int(max(range(len(start_rows)), key=lambda i: start_rows[i]["LogLik"]))
    mf["init"] = "nonzero_gap"
    mf["c_nonneg"] = bool(c_nonneg)
    mf["accelerate"] = str(accelerate).strip().lower()
    tech = dict(best.get("technical", {}))
    tech["starts"] = start_rows
    return {
        "label": "SCRM-h",
        "gamma": np.asarray(best["theta_s"], dtype=np.float64),
        "theta": np.asarray(best["theta_h"], dtype=np.float64),
        "params": best["params"],
        "specs": best["specs"],
        "modelfit": mf,
        "technical": tech,
        "raw": best,
    }


def _run_mirt(
    resp: np.ndarray,
    itemtype: str,
    work_dir: Path,
    tag: str,
    *,
    ic_only: bool = False,
) -> Dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    resp_path = work_dir / f"{tag}_resp.csv"
    prefix = work_dir / tag
    cols = {f"I{i+1}": resp[:, i] for i in range(resp.shape[1])}
    pd.DataFrame(cols).to_csv(resp_path, index=False)
    cmd = ["Rscript", str(R_SCRIPT), str(resp_path), itemtype, str(prefix)]
    if ic_only:
        cmd.append("ic_only")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"mirt failed ({itemtype}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    fit = pd.read_csv(f"{prefix}_fit.csv").iloc[0].to_dict()
    eap_path = Path(f"{prefix}_eap.csv")
    if eap_path.exists():
        eap_df = pd.read_csv(eap_path)
        eap = eap_df["eap"].to_numpy(dtype=np.float64)
        eap_se = (
            eap_df["eap_se"].to_numpy(dtype=np.float64)
            if "eap_se" in eap_df.columns
            else np.full_like(eap, np.nan)
        )
    else:
        eap = np.array([], dtype=np.float64)
        eap_se = np.array([], dtype=np.float64)
    ti_path = Path(f"{prefix}_testinfo.csv")
    if ti_path.exists():
        ti_df = pd.read_csv(ti_path)
        theta_grid = ti_df["theta"].to_numpy(dtype=np.float64)
        testinfo = ti_df["testinfo"].to_numpy(dtype=np.float64)
        se_asymp = ti_df["se_asymp"].to_numpy(dtype=np.float64)
    else:
        theta_grid = testinfo = se_asymp = np.array([], dtype=np.float64)
    item_coef = _read_mirt_coef_csv(Path(f"{prefix}_coef.csv"))
    return {
        "eap": eap,
        "eap_se": eap_se,  # person posterior SD; not the study SE metric
        "theta_grid": theta_grid,
        "testinfo": testinfo,
        "se_asymp": se_asymp,
        "se_at_0": float(fit["se_at_0"]) if "se_at_0" in fit and pd.notna(fit["se_at_0"]) else float("nan"),
        "mean_se_abs_le_2": float(fit["mean_se_abs_le_2"])
        if "mean_se_abs_le_2" in fit and pd.notna(fit["mean_se_abs_le_2"])
        else float("nan"),
        "median_se_abs_le_2": float(fit["median_se_abs_le_2"])
        if "median_se_abs_le_2" in fit and pd.notna(fit["median_se_abs_le_2"])
        else float("nan"),
        "modelfit": {
            "LogLik": float(fit["LogLik"]),
            "AIC": float(fit["AIC"]),
            "BIC": float(fit["BIC"]),
            "CAIC": float(fit.get("CAIC", np.nan)),
            "param_count": int(fit["param_count"]) if pd.notna(fit["param_count"]) else -1,
            "runtime_sec": float(fit["runtime_sec"]),
            "converged": bool(fit["converged"]),
        },
        "itemtype": itemtype,
        "item_coef": item_coef,
    }


def _read_mirt_coef_csv(path: Path) -> Optional[list]:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if not {"item", "cat", "ak", "d"}.issubset(df.columns):
        return None
    out = []
    for item in sorted(df["item"].unique()):
        sub = df[df["item"] == item].sort_values("cat")
        out.append(
            {
                "ak": sub["ak"].to_numpy(dtype=np.float64),
                "d": sub["d"].to_numpy(dtype=np.float64),
            }
        )
    return out


def fit_nrm(
    response_index: np.ndarray,
    work_dir: Optional[Path] = None,
    *,
    ic_only: bool = False,
) -> Dict:
    if work_dir is None:
        work_dir = Path(tempfile.mkdtemp(prefix="scrm_linked_nrm_"))
    out = _run_mirt(
        np.asarray(response_index, dtype=np.int64),
        "nominal",
        work_dir,
        "nrm",
        ic_only=ic_only,
    )
    out["label"] = "NRM"
    return out


def fit_gpcm(
    response_index: np.ndarray,
    state_design: Sequence,
    method: str,
    m: int,
    n: int,
    work_dir: Optional[Path] = None,
) -> Dict:
    method_u = method.upper()
    if work_dir is None:
        work_dir = Path(tempfile.mkdtemp(prefix=f"scrm_linked_gpcm_{method_u}_"))
    scores = build_score_matrix(response_index, state_design, method_u, m, n)
    out = _run_mirt(np.asarray(scores, dtype=np.int64), "gpcm", work_dir, f"gpcm_{method_u.lower()}")
    out["label"] = f"GPCM_{method_u}"
    out["method"] = method_u
    out["scores"] = scores
    return out


def fit_named(
    name: str,
    *,
    P: int,
    N: int,
    m_design,
    n_design,
    state_design,
    response_index: np.ndarray,
    m: int,
    n: int,
    work_dir: Optional[Path] = None,
    verbose: bool = False,
) -> Dict:
    """Dispatch by frozen protocol label."""
    key = name.strip()
    if key in ("SCRM-r", "SCRM-r_rho"):
        if key == "SCRM-r_rho":
            return fit_scrm_r_rho_warm(P, N, m_design, n_design, state_design, response_index, verbose)
        return fit_scrm_r_protocol(P, N, m_design, n_design, state_design, response_index, verbose)
    if key == "SCRM-rTree":
        return fit_scrm_r_tree_protocol(P, N, m_design, n_design, state_design, response_index, verbose)
    if key == "SCRM-h":
        return fit_scrm_h_protocol(P, N, m_design, n_design, state_design, response_index, verbose)
    if key == "SCRM-h_add":
        return fit_scrm_h_add(P, N, m_design, n_design, state_design, response_index, verbose)
    if key == "SCRM-r_free":
        return fit_scrm_r_free(P, N, m_design, n_design, state_design, response_index, verbose)
    if key == "NRM":
        return fit_nrm(response_index, work_dir=work_dir)
    if key.startswith("GPCM_"):
        method = key.split("_", 1)[1]
        return fit_gpcm(response_index, state_design, method, m, n, work_dir=work_dir)
    raise ValueError(f"Unknown model label: {name!r}")


def ic_table(fits: Dict[str, Dict], P: int, tag: str = "") -> pd.DataFrame:
    rows = []
    for label, fit in fits.items():
        rows.append(ic_row(label, fit["modelfit"], P, extra={"tag": tag}))
    return pd.DataFrame(rows)
