"""Incremental progress + basic result reporting for long simulation runs."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

Formatter = Callable[[List[Dict[str, Any]], Dict[str, Any], Dict[str, float]], str]


def _worker_finished(meta: Dict[str, Any]) -> bool:
    if "rep_complete" in meta:
        return int(meta["rep_complete"]) == 1
    return bool(meta.get("ok")) and not meta.get("error")


def _mean(rows: Sequence[Dict[str, Any]], key: str) -> Optional[float]:
    vals = [float(r[key]) for r in rows if key in r and _worker_finished(r)]
    return float(np.mean(vals)) if vals else None


def _fmt(x: Optional[float], nd: int = 3) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def s6_formatter(rows: List[Dict[str, Any]], last: Dict[str, Any], timing: Dict[str, float]) -> str:
    ok_rows = [r for r in rows if _worker_finished(r)]
    valid_rows = [r for r in ok_rows if int(r.get("nested_lrt_valid", 0)) == 1]
    parts = [
        f"[S6 progress] {timing['done']}/{timing['total']}",
        f"done={timing['n_ok']} err={timing['n_fail']}",
        f"valid={len(valid_rows)}",
        f"{timing['pct']:.1f}%",
        f"elapsed={timing['elapsed']:.0f}s",
        f"ETA={timing['eta']:.0f}s",
        f"~{timing['sec_per']:.1f}s/rep",
    ]
    if ok_rows:
        parts.append(f"rho_hat={_fmt(_mean(ok_rows, 'M1_rho_hat'))}")
        parts.append(f"reject={_fmt(_mean(ok_rows, 'reject_05'))}")
        parts.append(f"r_g={_fmt(_mean(ok_rows, 'M1_r_g'))}")
        parts.append(f"r_t={_fmt(_mean(ok_rows, 'M1_r_t'))}")
    tag = f"{last.get('nm', '?')} rho={last.get('rho_true', '?')}"
    if "N" in last and "P" in last:
        tag = f"{tag} N{last['N']} P{last['P']}"
    if "layer" in last:
        tag = f"{tag} {last['layer']}"
    status = "done" if _worker_finished(last) else "ERR"
    if _worker_finished(last):
        status = "valid" if int(last.get("nested_lrt_valid", 0)) == 1 else "invalid_fit"
    tail = f"last {tag} rep{last.get('rep', '?')} {status}"
    if _worker_finished(last):
        tail += (
            f" M0cv={int(last.get('M0_converged', last.get('M0_converged', 0)))}"
            f" M1cv={int(last.get('M1_converged', 0))}"
            f" M1ok={int(last.get('M1_fit_valid', last.get('M1_m1_fit_valid', 0)))}"
            f" rho_hat={_fmt(last.get('M1_rho_hat'))}"
            f" reject={int(last.get('reject_05', 0))}"
            f" sec={last.get('sec', 0):.1f}"
        )
    elif last.get("error"):
        tail += f" err={str(last['error'])[:60]}"
    return " | ".join(parts) + f" | {tail}"


def refit_formatter(rows: List[Dict[str, Any]], last: Dict[str, Any], timing: Dict[str, float]) -> str:
    """Refit progress: done=worker finished; conv=refit_converged (not ok/fail)."""
    done_rows = [r for r in rows if int(r.get("rep_complete", r.get("ok", 0))) == 1]
    conv_rows = [r for r in done_rows if int(r.get("refit_converged", 0)) == 1]
    parts = [
        f"[refit progress] {timing['done']}/{timing['total']}",
        f"done={len(done_rows)} err={timing['n_fail']}",
        f"conv={len(conv_rows)}",
        f"{timing['pct']:.1f}%",
        f"elapsed={timing['elapsed']:.0f}s",
        f"ETA={timing['eta']:.0f}s",
        f"~{timing['sec_per']:.1f}s/rep",
    ]
    if conv_rows:
        parts.append(f"b_rmse={_fmt(_mean(conv_rows, 'b_rmse'))}")
        parts.append(f"r_g={_fmt(_mean(conv_rows, 'r_g'))}")
    tag = last.get("nm") or "?"
    if "N" in last and "P" in last:
        tag = f"{tag} N{last['N']} P{last['P']}"
    if "layer" in last:
        tag = f"{tag} {last['layer']}"
    worker_ok = int(last.get("rep_complete", last.get("ok", 0))) == 1
    status = "done" if worker_ok else "ERR"
    if worker_ok:
        cv = int(last.get("refit_converged", 0))
        status = "converged" if cv else str(last.get("refit_status", "not_converged"))
    tail = f"last {tag} rep{last.get('rep', '?')} {status}"
    if worker_ok:
        tail += (
            f" refit_n_iter={last.get('refit_n_iter', '?')}"
            f" stop={last.get('refit_stop_reason', '?')}"
            f" sec={last.get('sec', 0):.1f}"
        )
    elif last.get("error"):
        tail += f" err={str(last['error'])[:60]}"
    return " | ".join(parts) + f" | {tail}"


def recovery_formatter(rows: List[Dict[str, Any]], last: Dict[str, Any], timing: Dict[str, float]) -> str:
    ok_rows = [r for r in rows if r.get("ok")]
    parts = [
        f"[{last.get('study', '?')} progress] {timing['done']}/{timing['total']}",
        f"ok={timing['n_ok']} fail={timing['n_fail']}",
        f"{timing['pct']:.1f}%",
        f"elapsed={timing['elapsed']:.0f}s",
        f"ETA={timing['eta']:.0f}s",
        f"~{timing['sec_per']:.1f}s/rep",
    ]
    if ok_rows:
        parts.append(f"b_rmse={_fmt(_mean(ok_rows, 'b_rmse'))}")
        parts.append(f"r_g={_fmt(_mean(ok_rows, 'r_g'))}")
        parts.append(f"r_t={_fmt(_mean(ok_rows, 'r_t'))}")
    tag = last.get("nm") or last.get("cell_key") or "?"
    if "N" in last and "P" in last:
        tag = f"{tag} N{last['N']} P{last['P']}"
    if "layer" in last:
        tag = f"{tag} {last['layer']}"
    status = "ok" if last.get("ok") else "FAIL"
    tail = f"last {tag} rep{last.get('rep', '?')} {status}"
    if last.get("ok"):
        tail += f" b_rmse={_fmt(last.get('b_rmse'))} r_g={_fmt(last.get('r_g'))} sec={last.get('sec', 0):.1f}"
    elif last.get("error"):
        tail += f" err={str(last['error'])[:60]}"
    return " | ".join(parts) + f" | {tail}"


def selection_formatter(rows: List[Dict[str, Any]], last: Dict[str, Any], timing: Dict[str, float]) -> str:
    ok_rows = [r for r in rows if _worker_finished(r)]
    valid_rows = [r for r in ok_rows if int(r.get("selection_valid", 0)) == 1]
    parts = [
        f"[S3 progress] {timing['done']}/{timing['total']}",
        f"done={timing['n_ok']} err={timing['n_fail']}",
        f"valid={len(valid_rows)}",
        f"{timing['pct']:.1f}%",
        f"elapsed={timing['elapsed']:.0f}s",
        f"ETA={timing['eta']:.0f}s",
    ]
    for crit in ("AIC", "BIC", "CAIC", "-2LL"):
        key = f"correct_{crit}"
        vals = [r[key] for r in ok_rows if key in r]
        if vals:
            parts.append(f"{crit}_acc={100 * np.mean(vals):.0f}%")
    tag = f"{last.get('unit', '?')}/{last.get('truth', '?')}"
    if last.get("P") is not None:
        tag = f"P{last['P']} {tag}"
    status = "done" if _worker_finished(last) else "ERR"
    if _worker_finished(last):
        status = "valid" if int(last.get("selection_valid", 0)) == 1 else "invalid_fit"
    tail = f"last {tag} rep{last.get('rep', '?')} {status}"
    if _worker_finished(last):
        tail += (
            f" rM0={int(last.get('m0_converged_SCRM-r', last.get('converged_SCRM-r_rho0', 0)))}"
            f" rM1={int(last.get('m1_fit_valid_SCRM-r_free', 0))}"
            f" hM0={int(last.get('m0_converged_SCRM-h', last.get('converged_SCRM-h_rho0', 0)))}"
            f" hM1={int(last.get('m1_fit_valid_SCRM-h_free', 0))}"
        )
        winners = [f"{c}→{last.get(f'winner_{c}', '?')}" for c in ("AIC", "BIC") if f"winner_{c}" in last]
        if winners:
            tail += " " + " ".join(winners)
    return " | ".join(parts) + f" | {tail}"


def construct_formatter(rows: List[Dict[str, Any]], last: Dict[str, Any], timing: Dict[str, float]) -> str:
    ok_rows = [r for r in rows if r.get("ok")]
    parts = [
        f"[S4 progress] {timing['done']}/{timing['total']}",
        f"ok={timing['n_ok']} fail={timing['n_fail']}",
        f"{timing['pct']:.1f}%",
        f"elapsed={timing['elapsed']:.0f}s",
        f"ETA={timing['eta']:.0f}s",
        f"~{timing['sec_per']:.1f}s/rep",
    ]
    if ok_rows:
        secs = [float(r["sec"]) for r in ok_rows if "sec" in r]
        if secs:
            parts.append(f"mean_sec={np.mean(secs):.1f}")
    tag = last.get("nm", "?")
    status = "ok" if last.get("ok") else "FAIL"
    tail = f"last {tag} rep{last.get('rep', '?')} {status} sec={last.get('sec', 0):.1f}"
    if last.get("n_model_errors"):
        tail += f" model_err={last['n_model_errors']}"
    return " | ".join(parts) + f" | {tail}"


class ProgressReporter:
    """Print + append rolling summaries as reps complete."""

    def __init__(
        self,
        study: str,
        total: int,
        *,
        log_path: Optional[Path] = None,
        report_every: int = 0,
        formatter: Formatter = recovery_formatter,
        cell_keys: Optional[Callable[[Dict[str, Any]], str]] = None,
        cell_size: int = 0,
    ) -> None:
        self.study = study
        self.total = max(0, int(total))
        self.log_path = Path(log_path) if log_path else None
        self.report_every = report_every or max(1, min(25, self.total // 40 or 1))
        self.formatter = formatter
        self.cell_keys = cell_keys
        self.cell_size = cell_size
        self.done = 0
        self.n_ok = 0
        self.n_fail = 0
        self.t0 = time.perf_counter()
        self.rows: List[Dict[str, Any]] = []
        self._cell_done: Dict[str, int] = {}
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            header = f"# {study} started {time.strftime('%Y-%m-%d %H:%M:%S')} total={self.total}\n"
            if not self.log_path.exists():
                self.log_path.write_text(header, encoding="utf-8")

    def note(self, meta: Dict[str, Any]) -> None:
        if not isinstance(meta, dict):
            return
        self.done += 1
        if _worker_finished(meta):
            self.n_ok += 1
        else:
            self.n_fail += 1
        self.rows.append(meta)
        if self.cell_keys and self.cell_size > 0:
            key = self.cell_keys(meta)
            self._cell_done[key] = self._cell_done.get(key, 0) + 1
            if self._cell_done[key] == self.cell_size:
                self._emit_cell(key)
        if self.done % self.report_every == 0 or self.done == self.total:
            self._emit(meta)

    def _timing(self) -> Dict[str, float]:
        elapsed = time.perf_counter() - self.t0
        sec_per = elapsed / self.done if self.done else 0.0
        eta = sec_per * max(0, self.total - self.done)
        pct = 100.0 * self.done / self.total if self.total else 100.0
        return {
            "done": float(self.done),
            "total": float(self.total),
            "n_ok": float(self.n_ok),
            "n_fail": float(self.n_fail),
            "elapsed": elapsed,
            "eta": eta,
            "sec_per": sec_per,
            "pct": pct,
        }

    def _emit(self, last: Dict[str, Any]) -> None:
        msg = self.formatter(self.rows, last, self._timing())
        print(msg, flush=True)
        self._append_log(msg)

    def _emit_cell(self, key: str) -> None:
        cell_rows = [r for r in self.rows if self.cell_keys and self.cell_keys(r) == key]
        ok_rows = [r for r in cell_rows if r.get("ok")]
        msg = (
            f"[{self.study} cell] {key} complete "
            f"ok={len(ok_rows)}/{len(cell_rows)}"
        )
        if ok_rows:
            if "M1_rho_hat" in ok_rows[0]:
                msg += (
                    f" rho_hat={_fmt(_mean(ok_rows, 'M1_rho_hat'))}"
                    f" reject={_fmt(_mean(ok_rows, 'reject_05'))}"
                    f" r_g={_fmt(_mean(ok_rows, 'M1_r_g'))}"
                    f" r_t={_fmt(_mean(ok_rows, 'M1_r_t'))}"
                )
            elif "b_rmse" in ok_rows[0]:
                msg += (
                    f" b_rmse={_fmt(_mean(ok_rows, 'b_rmse'))}"
                    f" r_g={_fmt(_mean(ok_rows, 'r_g'))}"
                    f" r_t={_fmt(_mean(ok_rows, 'r_t'))}"
                )
                if "empty_rate" in ok_rows[0]:
                    msg += f" empty={_fmt(_mean(ok_rows, 'empty_rate'), 4)}"
            for crit in ("AIC", "BIC", "CAIC", "-2LL"):
                ckey = f"correct_{crit}"
                vals = [r[ckey] for r in ok_rows if ckey in r]
                if vals:
                    msg += f" {crit}={100 * np.mean(vals):.0f}%"
            if "sec" in ok_rows[0]:
                msg += f" mean_sec={np.mean([r['sec'] for r in ok_rows]):.1f}"
        print(msg, flush=True)
        self._append_log(msg)

    def _append_log(self, msg: str) -> None:
        if self.log_path:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(msg + "\n")

    def finish(self, extra: str = "") -> None:
        timing = self._timing()
        msg = (
            f"[{self.study} done] {int(timing['n_ok'])}/{self.done} ok"
            f" fail={int(timing['n_fail'])}"
            f" elapsed={timing['elapsed']:.1f}s"
        )
        if extra:
            msg += f" | {extra}"
        print(msg, flush=True)
        self._append_log(msg)


def s1_cell_key(meta: Dict[str, Any]) -> str:
    return f"{meta.get('nm')} N{meta.get('N')} P{meta.get('P')}"


def s2_cell_key(meta: Dict[str, Any]) -> str:
    return f"{meta.get('nm')} {meta.get('layer')}"


def s3_cell_key(meta: Dict[str, Any]) -> str:
    p = meta.get("P")
    prefix = f"P{p}_" if p is not None else ""
    return f"{prefix}{meta.get('unit')}_{meta.get('truth')}"


def s4_cell_key(meta: Dict[str, Any]) -> str:
    return str(meta.get("nm"))


def s3plus_cell_key(meta: Dict[str, Any]) -> str:
    ks = meta.get("kappa_s")
    kr = meta.get("kappa_r")
    return f"{meta.get('nm')} ks{ks} kr{kr}"


def channel_gen_formatter(rows: List[Dict[str, Any]], last: Dict[str, Any], timing: Dict[str, float]) -> str:
    parts = [
        f"[S5 gen] {timing['done']}/{timing['total']}",
        f"ok={timing['n_ok']} fail={timing['n_fail']}",
        f"{timing['pct']:.1f}%",
        f"elapsed={timing['elapsed']:.0f}s",
        f"ETA={timing['eta']:.0f}s",
        f"~{timing['sec_per']:.2f}s/rep",
    ]
    tag = f"{last.get('nm')} ks{last.get('kappa_s')} kr{last.get('kappa_r')}"
    status = "ok" if last.get("ok") else "FAIL"
    tail = f"last {tag} rep{last.get('rep', '?')} {status} sec={last.get('sec_gen', last.get('sec', 0)):.2f}"
    return " | ".join(parts) + f" | {tail}"


def channel_fit_formatter(rows: List[Dict[str, Any]], last: Dict[str, Any], timing: Dict[str, float]) -> str:
    ok_rows = [r for r in rows if r.get("ok")]
    parts = [
        f"[S5 fit] {timing['done']}/{timing['total']}",
        f"ok={timing['n_ok']} fail={timing['n_fail']}",
        f"{timing['pct']:.1f}%",
        f"elapsed={timing['elapsed']:.0f}s",
        f"ETA={timing['eta']:.0f}s",
        f"~{timing['sec_per']:.1f}s/rep",
    ]
    if ok_rows:
        secs = [float(r["sec"]) for r in ok_rows if "sec" in r]
        if secs:
            parts.append(f"mean_sec={np.mean(secs):.1f}")
        wins = [r.get("bic_win_SCRM-r") for r in ok_rows if "bic_win_SCRM-r" in r]
        if wins:
            parts.append(f"BIC_SCRM-r={100 * np.mean(wins):.0f}%")
    tag = f"{last.get('nm')} ks{last.get('kappa_s')} kr{last.get('kappa_r')}"
    status = "ok" if last.get("ok") else "FAIL"
    tail = f"last {tag} rep{last.get('rep', '?')} {status} sec={last.get('sec', 0):.1f}"
    if last.get("ok") and "delta_BIC" in last:
        tail += f" dBIC={last['delta_BIC']:.1f}"
    elif last.get("error"):
        tail += f" err={str(last['error'])[:50]}"
    return " | ".join(parts) + f" | {tail}"


def channel_mirt_formatter(rows: List[Dict[str, Any]], last: Dict[str, Any], timing: Dict[str, float]) -> str:
    parts = [
        f"[S5 mirt] {timing['done']}/{timing['total']}",
        f"ok={timing['n_ok']} fail={timing['n_fail']}",
        f"{timing['pct']:.1f}%",
        f"elapsed={timing['elapsed']:.0f}s",
        f"ETA={timing['eta']:.0f}s",
        f"~{timing['sec_per']:.1f}s/rep",
    ]
    tag = f"{last.get('nm')} ks{last.get('kappa_s')} kr{last.get('kappa_r')}"
    status = "ok" if last.get("ok") else "FAIL"
    tail = f"last {tag} rep{last.get('rep', '?')} {status} sec={last.get('sec', 0):.1f}"
    if last.get("n_ok_models") is not None:
        tail += f" models={last.get('n_ok_models')}/{last.get('n_models')}"
    if last.get("error"):
        tail += f" err={str(last['error'])[:50]}"
    return " | ".join(parts) + f" | {tail}"


def print_grouped_summary(study: str, df: pd.DataFrame, group_cols: Iterable[str], metric_cols: Sequence[str]) -> None:
    if df.empty or "ok" not in df.columns:
        return
    ok = df[df.ok == 1]
    if ok.empty:
        print(f"[{study} summary] no successful reps yet", flush=True)
        return
    cols = [c for c in metric_cols if c in ok.columns]
    if not cols:
        return
    gcols = [c for c in group_cols if c in ok.columns]
    if not gcols:
        means = {c: ok[c].mean() for c in cols}
        print(f"[{study} summary] overall " + " ".join(f"{k}={means[k]:.3f}" for k in cols), flush=True)
        return
    g = ok.groupby(gcols, as_index=False)[cols].mean()
    print(f"[{study} summary] by {'/'.join(gcols)} ({len(ok)} ok):", flush=True)
    for _, row in g.iterrows():
        label = "/".join(str(row[c]) for c in gcols)
        metrics = " ".join(f"{c}={row[c]:.3f}" for c in cols)
        print(f"  {label}: {metrics}", flush=True)
