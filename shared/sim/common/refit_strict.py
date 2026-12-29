"""Continue EM from saved S1/S2 estimates with strict convergence (non-destructive)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from config import homogeneous_design
from estimators.ar_em_protocol import K_FINE, TOL_CHANGE, TOL_NLL
from estimators.scrm_r.fit_ar import fit_scrm_r_ar
from estimators.scrm_r.models_ar import make_scrm_r_specs
from sim.common.io import load_array, save_arrays, write_meta
from sim.common.recovery_fit import recovery_fit_fields, save_recovery_fit_artifacts
from sim.dgp.dgp_scrm_r_ar import align_scrm_r_estimate, loading_metrics_ar as loading_metrics_scrm_r
from sim.metrics import corr
from sim.sparse import rare_item_fraction

REFIT_SUBDIR = "refit_strict"
RESCUE_SUBDIR = "refit_rescue"
REFIT_PROTOCOL = "strict500_current_cycle_v3"

# S1/S2 strict continuation: fixed ρ=0, K=21, plain EM, up to 500 extra iters
MAX_ITER_REFIT_STRICT = 500

STRICT_EM_KW: Dict[str, Any] = {
    "coarse_to_fine": False,
    "K_fine": K_FINE,
    "cov_init": 0.0,
    "est_cov": False,
    "max_iter_single": MAX_ITER_REFIT_STRICT,
    "protect_fine": 0,
    "tol_nll": TOL_NLL,
    "tol_change_fine": TOL_CHANGE,
    "accelerate": "none",
    "stable_iter": 1,
    "stable_min_hits": 1,
    "require_both_criteria": False,
}


def _protocol_fields() -> Dict[str, Any]:
    return {
        "refit_protocol": REFIT_PROTOCOL,
        "stable_iter": int(STRICT_EM_KW["stable_iter"]),
        "stable_min_hits": int(STRICT_EM_KW["stable_min_hits"]),
        "require_both_criteria": int(bool(STRICT_EM_KW["require_both_criteria"])),
        "max_iter_single": int(STRICT_EM_KW["max_iter_single"]),
        "em_profile": "strict_continue",
    }

LL_DROP_ABS_TOL = 1e-4
LL_DROP_REL_TOL = 1e-8
PERTURB_SCALE = 0.02

RESCUE_STARTS: tuple[tuple[str, str], ...] = (
    ("cold", "cold"),
    ("current", "current"),
    ("perturbed", "perturbed"),
)


def refit_out_dir(rep_dir: Path, *, rescue: bool = False) -> Path:
    return Path(rep_dir) / (RESCUE_SUBDIR if rescue else REFIT_SUBDIR)


def _ll_drop_tol(ll_init: float) -> float:
    return max(LL_DROP_ABS_TOL, abs(ll_init) * LL_DROP_REL_TOL)


def _params_finite(params: Sequence[np.ndarray]) -> bool:
    return all(np.all(np.isfinite(p)) for p in params)


def _load_true_params(rep_dir: Path, n_items: int) -> List[np.ndarray]:
    return [load_array(rep_dir, f"param_true_{i}") for i in range(n_items)]


def _load_hat_params(rep_dir: Path, n_items: int) -> List[np.ndarray]:
    return [load_array(rep_dir, f"param_hat_{i}") for i in range(n_items)]


def _canonical_layer(rep_dir: Path, meta: Mapping[str, Any]) -> Any:
    """Prefer the S2 layer encoded in the directory over legacy corrupted metadata."""
    parent = Path(rep_dir).parent.name
    if parent.startswith("layer") and len(parent) > len("layer"):
        return parent[len("layer"):]
    return meta.get("layer")


def _normalize_gen_meta(rep_dir: Path, meta: Mapping[str, Any]) -> Dict[str, Any]:
    out = dict(meta)
    out["layer"] = _canonical_layer(rep_dir, out)
    return out


def _perturb_params(
    params: Sequence[np.ndarray],
    specs: Sequence,
    *,
    seed: int,
) -> List[np.ndarray]:
    """Perturb in increment / sum-zero space so monotone and sum-zero constraints hold."""
    from estimators.scrm_r.reparam_ar import embed_monotone_sumzero, extract_deltas

    rng = np.random.default_rng(seed)
    out: List[np.ndarray] = []
    for p, sp in zip(params, specs):
        beta = np.asarray(p, dtype=np.float64).copy()
        b = beta[sp.b_slice]
        if b.size > 1:
            b_free = b[:-1] + rng.normal(0.0, PERTURB_SCALE, size=b.size - 1)
            b_new = np.zeros_like(b)
            b_new[:-1] = b_free
            b_new[-1] = -float(np.sum(b_new[:-1]))
            beta[sp.b_slice] = b_new
        for sl in (sp.A_slice, sp.R_slice):
            levels = beta[sl]
            if levels.size < 2:
                continue
            d = np.maximum(extract_deltas(levels) + rng.normal(0.0, PERTURB_SCALE, size=levels.size - 1), 1e-8)
            beta[sl] = embed_monotone_sumzero(d)
        out.append(beta)
    return out


def _strict_em_accepted(mf: Mapping[str, Any], tech: Mapping[str, Any]) -> bool:
    """True only when EM stop reason matches the strict refit profile."""
    if not bool(mf.get("converged", False)):
        return False
    stop = str(mf.get("stop_reason", tech.get("stop_reason", "")))
    if stop in {"ll_revert", "max_iter", "nll", "param_change"}:
        return False
    if bool(STRICT_EM_KW.get("require_both_criteria", False)):
        return stop == "stable"
    return stop in {"nll", "param_change", "stable"}


def _evaluate_ll_at_params(
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence,
    response_index: np.ndarray,
    params: Sequence[np.ndarray],
) -> float:
    """Marginal log-likelihood at fixed params (K=21, ρ=0, no EM update)."""
    from estimators.scrm_r.fit import _build_cached_bundles, e_step_cached
    from estimators.scrm_r.models_ar import make_scrm_r_specs
    from estimators.scrm_r.quadrature import ghnodes_2d

    specs = make_scrm_r_specs(m_design, n_design, state_design)
    p = [np.asarray(x, dtype=np.float64) for x in params]
    (th0, th1), weight = ghnodes_2d(cov=0.0, K=K_FINE)
    bundles = _build_cached_bundles(specs, th0, th1)
    _, ll = e_step_cached(specs, p, response_index, bundles, weight, th0=th0, th1=th1)
    return float(ll)


def _strict_fit_once(
    P: int,
    N: int,
    m_design: Sequence[int],
    n_design: Sequence[int],
    state_design: Sequence,
    response_index: np.ndarray,
    *,
    params_init: Optional[Sequence[np.ndarray]],
    ll_init: float,
    start_id: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run one strict continuation attempt; return (fit_pack, status_row)."""
    t0 = time.perf_counter()
    try:
        out = fit_scrm_r_ar(
            P,
            N,
            m_design,
            n_design,
            state_design,
            response_index,
            params_init=params_init,
            verbose=False,
            **STRICT_EM_KW,
        )
    except Exception as exc:  # noqa: BLE001
        return {}, {
            **_protocol_fields(),
            "start_id": start_id,
            "refit_converged": 0,
            "refit_status": "error",
            "refit_stop_reason": "exception",
            "error": str(exc)[:300],
            "sec": time.perf_counter() - t0,
        }

    mf = out["modelfit"]
    tech = out.get("technical", {})
    ll_final = float(mf["LogLik"])
    stop_reason = str(mf.get("stop_reason", tech.get("stop_reason", "")))
    em_converged = _strict_em_accepted(mf, tech)

    status = "converged"
    refit_converged = int(em_converged)
    if not _params_finite(out["params"]) or not np.isfinite(ll_final):
        status = "non_finite"
        refit_converged = 0
    elif ll_final < ll_init - _ll_drop_tol(ll_init):
        status = "ll_drop"
        refit_converged = 0
        stop_reason = "ll_drop_vs_init"
    elif not em_converged:
        if stop_reason == "ll_revert":
            status = "ll_revert"
        elif stop_reason == "max_iter":
            status = "max_iter"
        else:
            status = "not_converged"
        refit_converged = 0

    fit_pack = {
        "label": "SCRM-r",
        "gamma": np.asarray(out["theta_s"], dtype=np.float64),
        "theta": np.asarray(out["theta_h"], dtype=np.float64),
        "params": out["params"],
        "specs": out["specs"],
        "modelfit": dict(mf),
        "technical": dict(tech),
        "raw": out,
        "cov_est": float(out.get("cov_est", 0.0)),
    }
    row = {
        "start_id": start_id,
        "refit_converged": refit_converged,
        "refit_status": status,
        "refit_stop_reason": stop_reason,
        "refit_n_iter": int(mf.get("n_iter", tech.get("itertime_fine", 0))),
        "LogLik_init": float(ll_init),
        "LogLik": ll_final,
        "LogLik_delta": float(ll_final - ll_init),
        "last_nll_rate": float(mf.get("last_nll_rate", float("nan"))),
        "last_param_change": float(mf.get("last_param_change", float("nan"))),
        **_protocol_fields(),
        "sec": time.perf_counter() - t0,
    }
    return fit_pack, row


def _save_em_trace(fit_pack: Dict[str, Any], row: Mapping[str, Any]) -> bool:
    """Persist LL/change trajectories for non-converged refits (diagnostics)."""
    if int(row.get("refit_converged", 0)) == 1:
        return False
    tech = fit_pack.get("technical", {})
    raw = fit_pack.get("raw", {})
    tech_f = raw.get("technical", tech) if isinstance(raw, dict) else tech
    ll_list = tech_f.get("LL_list") or tech.get("LL_list")
    change_list = tech_f.get("change_list") or tech.get("change_list")
    if not ll_list and not change_list:
        return False
    trace = {
        "LL_list": [float(x) for x in ll_list],
        "change_list": [float(x) for x in change_list],
        "stop_reason": str(row.get("refit_stop_reason", "")),
        "n_iter": int(row.get("refit_n_iter", 0)),
        "last_nll_rate": float(row.get("last_nll_rate", float("nan"))),
        "last_param_change": float(row.get("last_param_change", float("nan"))),
    }
    out_dir = row.get("_out_dir")
    if out_dir is None:
        return False
    trace_path = Path(out_dir) / "em_trace.json"
    trace_path.write_text(json.dumps(trace), encoding="utf-8")
    return True


def _build_recovery_row(
    fit_pack: Dict[str, Any],
    *,
    gen_meta: Mapping[str, Any],
    true_gamma: np.ndarray,
    true_theta: np.ndarray,
    true_params: Sequence[np.ndarray],
    response_index: np.ndarray,
    state_design: Sequence,
    status_row: Mapping[str, Any],
) -> Dict[str, Any]:
    g, t, params, flip_g, flip_t = align_scrm_r_estimate(
        fit_pack["gamma"],
        fit_pack["theta"],
        true_gamma,
        true_theta,
        fit_pack["params"],
        fit_pack["specs"],
    )
    met = loading_metrics_scrm_r(true_params, params, fit_pack["specs"])
    sp = rare_item_fraction(response_index, state_design)
    fit_for_fields = {
        "label": "SCRM-r",
        "cov_est": fit_pack.get("cov_est", 0.0),
        "modelfit": fit_pack["modelfit"],
        "technical": fit_pack.get("technical", {}),
        "raw": fit_pack.get("raw"),
    }
    row = {
        **{k: gen_meta[k] for k in gen_meta if k != "params"},
        "study": gen_meta.get("study", ""),
        "fit": "SCRM-r",
        "rep_complete": 1,
        "ok": 1,
        "refit_stage": status_row.get("refit_stage", "continue"),
        "r_g": corr(g, true_gamma),
        "r_t": corr(t, true_theta),
        "flip_g": int(flip_g),
        "flip_t": int(flip_t),
        "empty_rate": sp["empty_rate"],
        "layer": sp.get("layer", gen_meta.get("layer")),
        "q_item": sp["q_item"],
        **recovery_fit_fields(fit_for_fields, g, t),
        **met,
        **status_row,
    }
    # recovery_fit_fields overwrites converged/stop_reason — restore refit-specific names
    row["converged"] = int(status_row.get("refit_converged", 0))
    row["stop_reason"] = str(status_row.get("refit_stop_reason", ""))
    row["fit_valid"] = int(status_row.get("refit_converged", 0))
    return row


def _save_refit_artifacts(
    out_dir: Path,
    fit_pack: Dict[str, Any],
    row: Dict[str, Any],
    *,
    n_items: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    row = dict(row)
    row["_out_dir"] = str(out_dir)
    if not int(row.get("refit_converged", 0)):
        _save_em_trace(fit_pack, row)
    g = fit_pack["gamma"]
    t = fit_pack["theta"]
    save_arrays(out_dir, gamma_hat=g, theta_hat=t)
    for i, p in enumerate(fit_pack["params"]):
        save_arrays(out_dir, **{f"param_hat_{i}": p})
    save_recovery_fit_artifacts(out_dir, fit_pack, row, n_items=n_items)
    row.pop("_out_dir", None)
    if not int(row.get("refit_converged", 0)):
        row["em_trace_saved"] = int((out_dir / "em_trace.json").is_file())
    write_meta(out_dir, row)


def rep_has_original_fit(rep_dir: Path) -> bool:
    rep_dir = Path(rep_dir)
    meta_path = rep_dir / "meta.json"
    if not meta_path.is_file():
        return False
    if not (rep_dir / "response_index.npy").is_file():
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if int(meta.get("ok", 0)) != 1:
        return False
    n = int(meta.get("N", 0))
    return all((rep_dir / f"param_hat_{i}.npy").is_file() for i in range(n))


def rep_refit_done(rep_dir: Path, *, rescue: bool = False) -> bool:
    out = refit_out_dir(rep_dir, rescue=rescue)
    meta_path = out / "meta.json"
    if not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return str(meta.get("refit_protocol", "")) == REFIT_PROTOCOL


def continue_refit_rep(
    rep_dir: Path,
    *,
    rescue: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    """Continue EM from saved hat; write to refit_strict/ (or refit_rescue/)."""
    rep_dir = Path(rep_dir)
    if not rep_has_original_fit(rep_dir):
        return {"ok": 0, "refit_status": "no_original_fit", "rep_dir": str(rep_dir)}
    if rep_refit_done(rep_dir, rescue=rescue) and not force:
        meta = json.loads(refit_out_dir(rep_dir, rescue=rescue).joinpath("meta.json").read_text())
        return {"ok": 1, "skipped": 1, **meta}

    gen_meta = _normalize_gen_meta(
        rep_dir,
        json.loads((rep_dir / "meta.json").read_text(encoding="utf-8")),
    )
    n, m, N, P = int(gen_meta["n"]), int(gen_meta["m"]), int(gen_meta["N"]), int(gen_meta["P"])
    m_design, n_design, state_design = homogeneous_design(N, m, n)
    response_index = load_array(rep_dir, "response_index")
    true_gamma = load_array(rep_dir, "gamma_true")
    true_theta = load_array(rep_dir, "theta_true")
    true_params = _load_true_params(rep_dir, N)
    hat_params = _load_hat_params(rep_dir, N)
    ll_hat = _evaluate_ll_at_params(m_design, n_design, state_design, response_index, hat_params)

    out_dir = refit_out_dir(rep_dir, rescue=rescue)
    attempts: List[Dict[str, Any]] = []

    if not rescue:
        fit_pack, status = _strict_fit_once(
            P,
            N,
            m_design,
            n_design,
            state_design,
            response_index,
            params_init=hat_params,
            ll_init=ll_hat,
            start_id="current",
        )
        status["refit_stage"] = "continue"
        if not fit_pack:
            write_meta(out_dir, {**gen_meta, **status, "ok": 0, "rep_complete": 0})
            return {**status, "ok": 0}
        row = _build_recovery_row(
            fit_pack,
            gen_meta=gen_meta,
            true_gamma=true_gamma,
            true_theta=true_theta,
            true_params=true_params,
            response_index=response_index,
            state_design=state_design,
            status_row=status,
        )
        _save_refit_artifacts(out_dir, fit_pack, row, n_items=N)
        return row

    # Multi-start rescue for failed continue
    seed_base = int(gen_meta.get("seed", 0))
    starts: List[tuple[str, Optional[List[np.ndarray]], float]] = []
    cold_specs = make_scrm_r_specs(m_design, n_design, state_design)
    cold_init = [sp.init_param(response_index[:, i], kickoff_point=0.01) for i, sp in enumerate(cold_specs)]
    ll_cold = _evaluate_ll_at_params(m_design, n_design, state_design, response_index, cold_init)
    starts.append(("cold", cold_init, ll_cold))
    continued_dir = refit_out_dir(rep_dir, rescue=False)
    if all((continued_dir / f"param_hat_{i}.npy").is_file() for i in range(N)):
        current_params = _load_hat_params(continued_dir, N)
        current_id = "continued"
    else:
        current_params = hat_params
        current_id = "original"
    ll_current = _evaluate_ll_at_params(
        m_design, n_design, state_design, response_index, current_params
    )
    starts.append((current_id, current_params, ll_current))
    specs = make_scrm_r_specs(m_design, n_design, state_design)
    perturbed_params = _perturb_params(current_params, specs, seed=seed_base + 17)
    ll_perturbed = _evaluate_ll_at_params(
        m_design, n_design, state_design, response_index, perturbed_params
    )
    starts.append(
        (
            "perturbed",
            perturbed_params,
            ll_perturbed,
        )
    )

    best_pack: Dict[str, Any] | None = None
    best_row: Dict[str, Any] | None = None
    best_ll = -np.inf

    for start_id, p_init, ll_init in starts:
        fit_pack, status = _strict_fit_once(
            P,
            N,
            m_design,
            n_design,
            state_design,
            response_index,
            params_init=p_init,
            ll_init=ll_init,
            start_id=start_id,
        )
        status["refit_stage"] = "rescue"
        attempts.append(status)
        if not status.get("refit_converged"):
            continue
        ll = float(status.get("LogLik", -np.inf))
        if ll < ll_current - _ll_drop_tol(ll_current):
            status["refit_converged"] = 0
            status["refit_status"] = "ll_drop"
            status["refit_stop_reason"] = "ll_drop_vs_continued"
            continue
        if ll > best_ll:
            best_ll = ll
            best_pack = fit_pack
            best_row = status

    rescue_meta = {
        **gen_meta,
        **_protocol_fields(),
        "refit_stage": "rescue",
        "rescue_attempts": attempts,
        "n_rescue_tried": len(attempts),
        "n_rescue_converged": int(sum(int(a.get("refit_converged", 0)) for a in attempts)),
    }
    if best_pack is not None and best_row is not None:
        row = _build_recovery_row(
            best_pack,
            gen_meta=gen_meta,
            true_gamma=true_gamma,
            true_theta=true_theta,
            true_params=true_params,
            response_index=response_index,
            state_design=state_design,
            status_row=best_row,
        )
        row["rescue_winner"] = best_row.get("start_id", "")
        row.update({k: rescue_meta[k] for k in ("rescue_attempts", "n_rescue_tried", "n_rescue_converged")})
        _save_refit_artifacts(out_dir, best_pack, row, n_items=N)
        return row

    fail = {
        **rescue_meta,
        "ok": 0,
        "rep_complete": 0,
        "refit_converged": 0,
        "refit_status": "rescue_failed",
        "refit_stop_reason": "rescue_failed",
    }
    write_meta(out_dir, fail)
    return fail


def iter_refit_jobs(
    raw_root: Path,
    *,
    study: str,
    rescue: bool = False,
    resume: bool = True,
    only_failed: bool = False,
) -> List[Dict[str, Any]]:
    """List rep dirs for S1 or S2 refit."""
    raw_root = Path(raw_root)
    jobs: List[Dict[str, Any]] = []
    for meta_path in sorted(raw_root.glob("**/meta.json")):
        rep_dir = meta_path.parent
        if rep_dir.name in {REFIT_SUBDIR, RESCUE_SUBDIR, "fit"}:
            continue
        if not rep_has_original_fit(rep_dir):
            continue
        if only_failed:
            cont_meta = refit_out_dir(rep_dir, rescue=False) / "meta.json"
            if not cont_meta.is_file():
                continue
            rec = json.loads(cont_meta.read_text(encoding="utf-8"))
            if int(rec.get("refit_converged", rec.get("converged", 0))) == 1:
                continue
        if resume and rep_refit_done(rep_dir, rescue=rescue):
            continue
        gen = _normalize_gen_meta(
            rep_dir,
            json.loads(meta_path.read_text(encoding="utf-8")),
        )
        jobs.append(
            {
                "study": study,
                "rep_dir": str(rep_dir),
                "rescue": rescue,
                "nm": gen.get("nm", ""),
                "N": gen.get("N"),
                "P": gen.get("P"),
                "layer": gen.get("layer"),
                "rep": gen.get("rep"),
            }
        )
    return jobs
