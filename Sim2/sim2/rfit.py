"""Persistent R/`mirt` worker pool plumbing, one R process per Python worker.

Design
------
``sim2.fit`` runs a ``spawn`` process pool.  Each worker process that is handed an
R model starts **one** ``Rscript r/fit_mirt_worker.R`` child and reuses it for the
rest of its life: ``library(mirt)`` costs ~1.5 s and loading it per fit would waste
more time than the fits themselves.

Three consequences worth knowing:

* the worker script talks over stdin tokens (``FITBIN`` / ``DONE`` / ``QUIT``) and
  exchanges binary payloads through two worker-private files in a temp dir, so no
  sockets and no shared paths between workers -- two workers can never collide;
* if the R child dies, the next call detects it and raises with its stderr, rather
  than hanging until the scheduler's timeout;
* ``Rscript`` is looked up once; when it is missing the R models are reported as
  unavailable and the Python four still run (``run_sim2_fit.sh --models ...`` or the
  audit will show them missing), instead of the whole run dying.

Fidelity: the R script uses the published settings verbatim -- ``quadpts = 61``,
``technical = list(NCYCLES = 2000)``, ``SE = FALSE``, ``verbose = FALSE``, person
scores by EAP on a single dimension.
"""
from __future__ import annotations

import atexit
import collections
import os
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
WORKER_SCRIPT = PKG_ROOT / "r" / "fit_mirt_worker.R"

_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


# --------------------------------------------------------------------------- probe
def rscript_path() -> Optional[str]:
    """Locate ``Rscript``; ``None`` when R is not installed."""
    return os.environ.get("SIM2_RSCRIPT") or shutil.which("Rscript")


def mirt_available(timeout: float = 60.0) -> Dict[str, Any]:
    """Whether ``Rscript`` + ``mirt`` are usable, with the version for the log."""
    exe = rscript_path()
    if not exe:
        return {"available": False, "rscript": None, "mirt": None,
                "error": "找不到 Rscript（装 R 或设置 SIM2_RSCRIPT）"}
    if not WORKER_SCRIPT.is_file():
        return {"available": False, "rscript": exe, "mirt": None,
                "error": f"缺少 {WORKER_SCRIPT}"}
    try:
        out = subprocess.run(
            [exe, "--vanilla", "-e",
             'cat(as.character(packageVersion("mirt")), "\\n")'],
            capture_output=True, text=True, timeout=timeout,
            env=_r_env(),
        )
        if out.returncode != 0:
            return {"available": False, "rscript": exe, "mirt": None,
                    "error": (out.stderr or out.stdout or "").strip()[-400:]}
        return {"available": True, "rscript": exe,
                "mirt": (out.stdout or "").strip().splitlines()[-1] if out.stdout else "",
                "error": ""}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "rscript": exe, "mirt": None,
                "error": f"{type(exc).__name__}: {exc}"}


def _r_env() -> Dict[str, str]:
    env = os.environ.copy()
    for key in _THREAD_ENV:
        env[key] = "1"
    return env


# --------------------------------------------------------------------------- pack
def _pack_i32(n: int) -> bytes:
    return int(n).to_bytes(4, "little", signed=True)


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return _pack_i32(len(b)) + b


def write_fit_pack(path: Path, tasks: Sequence[Dict[str, Any]]) -> None:
    """Serialise ``[{name, itemtype, mat}]`` into the binary the R worker reads."""
    chunks = [_pack_i32(len(tasks))]
    for t in tasks:
        mat = np.ascontiguousarray(t["mat"], dtype=np.int32)
        p, n = mat.shape
        chunks.append(_pack_str(str(t["name"])))
        chunks.append(_pack_str(str(t["itemtype"])))
        chunks.append(_pack_i32(p))
        chunks.append(_pack_i32(n))
        chunks.append(mat.tobytes(order="C"))
    path.write_bytes(b"".join(chunks))


def read_fit_pack(path: Path) -> List[Dict[str, Any]]:
    """Parse the worker's reply: one dict per fitted model."""
    buf = Path(path).read_bytes()
    n_models, i = struct.unpack_from("<i", buf, 0)[0], 4
    out: List[Dict[str, Any]] = []
    for _ in range(n_models):
        name_len, i = struct.unpack_from("<i", buf, i)[0], i + 4
        name = buf[i : i + name_len].decode("utf-8")
        i += name_len
        ok, i = struct.unpack_from("<i", buf, i)[0], i + 4
        err_len, i = struct.unpack_from("<i", buf, i)[0], i + 4
        err = buf[i : i + err_len].decode("utf-8", "replace")
        i += err_len
        runtime, ll, aic, bic = struct.unpack_from("<dddd", buf, i)
        i += 32
        npar, i = struct.unpack_from("<i", buf, i)[0], i + 4
        conv, i = struct.unpack_from("<i", buf, i)[0], i + 4
        plen, i = struct.unpack_from("<i", buf, i)[0], i + 4
        eap = np.frombuffer(buf, dtype="<f8", count=plen, offset=i).copy() if plen else np.zeros(0)
        i += 8 * plen
        klen, i = struct.unpack_from("<i", buf, i)[0], i + 4
        keep = np.frombuffer(buf, dtype="<i4", count=klen, offset=i).copy() if klen else np.zeros(0, dtype=np.int32)
        i += 4 * klen
        coef_nrow, i = struct.unpack_from("<i", buf, i)[0], i + 4
        coef_ncol, i = struct.unpack_from("<i", buf, i)[0], i + 4
        coef_len = max(0, coef_nrow * coef_ncol)
        coef_flat = (
            np.frombuffer(buf, dtype="<f8", count=coef_len, offset=i).copy()
            if coef_len else np.zeros(0)
        )
        i += 8 * coef_len
        item_coef = (
            coef_flat.reshape((coef_nrow, coef_ncol), order="F")
            if coef_len else np.zeros((0, 0))
        )
        out.append({
            "name": name,
            "ok": int(ok) == 1,
            "error": err,
            "runtime_sec": float(runtime),
            "LogLik": float(ll),
            "AIC": float(aic),
            "BIC": float(bic),
            "param_count": int(npar),
            "converged": int(conv) == 1,
            "eap": eap,
            "keep_idx": keep,
            "item_coef": item_coef,
        })
    return out


# --------------------------------------------------------------------------- daemon
class MirtWorker:
    """One persistent ``Rscript`` child process."""

    def __init__(self, work_dir: Path, *, ready_timeout: float = 180.0) -> None:
        exe = rscript_path()
        if not exe:
            raise FileNotFoundError("找不到 Rscript：装 R，或设置 SIM2_RSCRIPT 指向它")
        if not WORKER_SCRIPT.is_file():
            raise FileNotFoundError(f"缺少 R worker 脚本：{WORKER_SCRIPT}")
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.in_path = self.work_dir / "in.bin"
        self.out_path = self.work_dir / "out.bin"
        self.proc = subprocess.Popen(
            [exe, "--vanilla", str(WORKER_SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=_r_env(),
        )
        self._err: collections.deque = collections.deque(maxlen=80)
        threading.Thread(target=self._drain_stderr, daemon=True).start()
        self._wait_token("READY", timeout=ready_timeout)

    # -- plumbing ----------------------------------------------------------
    def _drain_stderr(self) -> None:
        if self.proc.stderr is None:
            return
        for line in self.proc.stderr:
            self._err.append(line.rstrip("\n"))

    def _wait_token(self, token: str, *, timeout: float) -> None:
        assert self.proc.stdout is not None
        t0 = time.perf_counter()
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"mirt worker 退出（rc={self.proc.returncode}）："
                    + "\n".join(self._err)[-800:]
                )
            if time.perf_counter() - t0 > timeout:
                raise TimeoutError(
                    f"mirt worker 等了 {timeout:.0f}s 仍未返回 {token}："
                    + "\n".join(self._err)[-800:]
                )
            line = self.proc.stdout.readline()
            if not line:
                continue
            got = line.strip()
            if got == token:
                return
            if got.startswith("ERR"):
                raise RuntimeError(f"mirt worker {got}：" + "\n".join(self._err)[-800:])

    # -- public ------------------------------------------------------------
    def fit(self, tasks: Sequence[Dict[str, Any]], *, timeout: float = 900.0) -> List[Dict[str, Any]]:
        if not tasks:
            return []
        if self.proc.poll() is not None:
            raise RuntimeError("mirt worker 已退出，不能再提交任务")
        assert self.proc.stdin is not None
        write_fit_pack(self.in_path, tasks)
        self.proc.stdin.write("FITBIN\n")
        self.proc.stdin.write(f"{self.in_path}\n")
        self.proc.stdin.write(f"{self.out_path}\n")
        self.proc.stdin.flush()
        try:
            self._wait_token("DONE", timeout=timeout)
        except TimeoutError:
            # The child is still inside mirt(), still reading the payload files we
            # are about to overwrite.  Killing it is the only safe move: leaving it
            # alive would make the *next* task read a half-written out.bin and
            # report numbers belonging to a previous fit.
            self.kill()
            raise
        return read_fit_pack(self.out_path)

    def kill(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            pass

    def close(self) -> None:
        if self.proc.poll() is not None:
            return
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
        except (BrokenPipeError, ValueError):
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


_WORKER: Optional[MirtWorker] = None


def get_worker() -> MirtWorker:
    """The calling process's R child, started on first use and kept alive.

    Restarted automatically when the previous child died (killed after a timeout,
    out of memory, R crash): a broken child must cost one fit, not the whole run.
    """
    global _WORKER
    if _WORKER is not None and _WORKER.proc.poll() is not None:
        _WORKER = None
    if _WORKER is None:
        _WORKER = MirtWorker(Path(tempfile.mkdtemp(prefix="sim2_mirt_")))
        atexit.register(_WORKER.close)
    return _WORKER


def close_worker() -> None:
    """Shut the R child down (called at the end of a pool worker)."""
    global _WORKER
    if _WORKER is not None:
        try:
            _WORKER.close()
        finally:
            _WORKER = None


# --------------------------------------------------------------------------- fit
def fit_r_model(task: Dict[str, Any], *, resume: bool = False) -> Dict[str, Any]:
    """Fit one R model on one replication and write the same record shape.

    Deliberately mirrors ``sim2.fit._fit_task``: one ``fit_<tag>.json`` with the
    same keys, ``theta_<tag>.npy`` with ``D = 1`` for these models, and
    ``params_<tag>.npy`` with mirt's item-coefficient matrix padded back to N rows
    (dropped constant items become NaN rows, and their indices are recorded).

    Runs inside a pool worker, so every import is local; the R child is cached per
    process by ``get_worker``.
    """
    import numpy as _np

    import config_sim2 as _C
    import protocol_sim2 as _PR
    from sim2 import layout as _layout
    from sim2 import scores as _scores
    from sim2 import storage as _st
    from sim2.dgp import homogeneous_design as _design
    from sim2.metrics import (
        ic_from_loglik as _ic,
        person_observed_summaries as _obs,
        unidim_metrics as _uni,
    )

    rd = Path(task["rep_dir"])
    model = str(task["model"])
    t_start = time.perf_counter()

    meta = _layout.read_json(_layout.meta_path(rd))
    if not bool(meta.get("ok", 0)):
        return {"ok": 0, "stage": "fit_failed", "rep_dir": str(rd), "model": model,
                "error": "data meta.json missing or ok=0"}

    P = int(meta["P"])
    N = int(meta["N"])
    m_design, n_design, state_design = _design(N, int(meta["m"]), int(meta["n"]))

    base = {
        "study": "Sim2",
        "stage": "fit",
        "protocol": _PR.FIT_PROTOCOL_R,
        "protocol_fingerprint": _PR.protocol_fingerprint(),
        "nm": meta["nm"],
        "n": int(meta["n"]),
        "m": int(meta["m"]),
        "kappa_s": float(meta["kappa_s"]),
        "kappa_r": float(meta["kappa_r"]),
        "rep": int(meta["rep"]),
        "seed": int(meta.get("seed", -1)),
        "P": P,
        "N": N,
        "rep_dir": str(rd),
        "model": model,
        "model_family": "unidim-mirt",
        "quadrature": 61,
        "est_cov": 0,
    }

    def _fail(msg: str) -> Dict[str, Any]:
        rec = {**base, "ok": 0, "converged": 0, "error": str(msg)[:800],
               "backend": "r-mirt",
               "runtime_sec": float(time.perf_counter() - t_start)}
        _st.write_json(rd / _st.fit_name(_layout.model_tag(model)), rec)
        return rec

    try:
        resp = _np.load(rd / _st.RESPONSE)
        mat = _scores.matrix_for(model, resp, state_design, int(meta["m"]), int(meta["n"]))
        itemtype = _scores.itemtype_for(model)
        row = get_worker().fit(
            [{"name": model, "itemtype": itemtype, "mat": mat}],
            timeout=float(_C.R_FIT_TIMEOUT),
        )[0]
    except Exception as exc:  # noqa: BLE001
        return _fail(f"{type(exc).__name__}: {exc}")

    if not row["ok"]:
        return _fail(row.get("error") or "mirt failed")

    eap = _np.asarray(row["eap"], dtype=_np.float64).ravel()
    if eap.shape[0] != P:
        return _fail(f"EAP length {eap.shape[0]} != P={P}")
    q = int(row["param_count"])
    if q <= 0:
        return _fail(f"mirt param_count={q}（无法用于信息准则）")

    gamma_true = _np.load(rd / _st.GAMMA)
    theta_true = _np.load(rd / _st.THETA_TRUE)
    obs = _obs(resp, state_design)
    met = _uni(score=eap, gamma_true=gamma_true, theta_true=theta_true, obs=obs)

    keep = _np.asarray(row["keep_idx"], dtype=int).ravel()
    coef = _np.asarray(row["item_coef"], dtype=_np.float64)
    n_items_used = int(keep.size)
    if coef.ndim == 2 and coef.shape[0] != n_items_used:
        # defensive: the R side writes row-major (nrow, ncol); a transposed read
        # would silently attach coefficients to the wrong items
        if coef.shape[1] == n_items_used:
            coef = coef.T
        else:
            return _fail(f"item_coef {coef.shape} 与保留题目数 {n_items_used} 不符")
    params = _np.full((N, coef.shape[1] if coef.ndim == 2 else 0), _np.nan)
    if coef.ndim == 2 and n_items_used:
        for j, idx in enumerate(keep):
            if 1 <= int(idx) <= N:
                params[int(idx) - 1, :] = coef[j, :]

    tag = _layout.model_tag(model)
    _st.save_model(rd, tag, theta=eap[:, None], params=params if params.size else None)

    ic = _ic(row["LogLik"], q, P)
    rec = {
        **base,
        "ok": 1,
        "converged": int(bool(row["converged"])),
        "stop_reason": "converged" if row["converged"] else "mirt-not-converged",
        "n_iter": -1,                     # mirt does not expose EM cycle count
        "backend": "r-mirt",
        "q": q,
        "rho": 0.0,
        "loglik": float(row["LogLik"]),
        "neg2LL": float(ic["neg2LL"]),
        "AIC": float(ic["AIC"]),
        "BIC": float(ic["BIC"]),
        "CAIC": float(ic["CAIC"]),
        "mirt_AIC": float(row["AIC"]),
        "mirt_BIC": float(row["BIC"]),
        "mirt_itemtype": itemtype,
        "n_items_used": n_items_used,
        "n_items_dropped": int(N - n_items_used),
        "dropped_item_idx": ",".join(
            str(i + 1) for i in range(N) if (i + 1) not in set(keep.tolist())
        ),
        **{k: float(v) for k, v in met.items()},
        "rmse_A_s": float("nan"),
        "corr_A_s": float("nan"),
        "rel_rmse_A_s": float("nan"),
        "span_A_s_true": float("nan"),
        "runtime_sec": float(row["runtime_sec"]),
        "error": "",
    }
    _st.write_json(rd / _st.fit_name(tag), rec)
    return rec
