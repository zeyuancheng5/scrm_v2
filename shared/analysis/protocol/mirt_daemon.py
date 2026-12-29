"""One persistent R/mirt process per shard; binary in/out files reused."""
from __future__ import annotations

import atexit
import collections
import os
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from paths import ROOT

WORKER_SCRIPT = ROOT / "r" / "fit_mirt_worker.R"

_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _r_env() -> dict:
    env = os.environ.copy()
    for key in _THREAD_ENV:
        env[key] = "1"
    return env


def _pack_i32(n: int) -> bytes:
    return int(n).to_bytes(4, "little", signed=True)


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return _pack_i32(len(b)) + b


def write_fit_pack(path: Path, tasks: Sequence[Dict]) -> None:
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


def _read_i32(buf: bytes, i: int) -> tuple[int, int]:
    return struct.unpack_from("<i", buf, i)[0], i + 4


def _read_str(buf: bytes, i: int) -> tuple[str, int]:
    n, i = _read_i32(buf, i)
    return buf[i : i + n].decode("utf-8"), i + n


def read_fit_pack(path: Path) -> List[Dict]:
    buf = path.read_bytes()
    n_models, i = _read_i32(buf, 0)
    out: List[Dict] = []
    for _ in range(n_models):
        name, i = _read_str(buf, i)
        ok, i = _read_i32(buf, i)
        err, i = _read_str(buf, i)
        runtime, ll, aic, bic = struct.unpack_from("<dddd", buf, i)
        i += 32
        npar, i = _read_i32(buf, i)
        conv, i = _read_i32(buf, i)
        plen, i = _read_i32(buf, i)
        eap = np.frombuffer(buf, dtype="<f8", count=plen, offset=i).copy() if plen else np.zeros(0)
        i += 8 * plen
        coef_nrow, i = _read_i32(buf, i)
        coef_ncol, i = _read_i32(buf, i)
        coef_len = max(0, coef_nrow * coef_ncol)
        coef_flat = np.frombuffer(buf, dtype="<f8", count=coef_len, offset=i).copy() if coef_len else np.zeros(0)
        i += 8 * coef_len
        item_coef = coef_flat.reshape((coef_nrow, coef_ncol), order="F") if coef_len else np.zeros((0, 0))
        out.append(
            {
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
                "item_coef": item_coef,
            }
        )
    return out


class MirtDaemon:
    def __init__(self, work_dir: Path, *, ready_timeout: float = 90.0) -> None:
        if not WORKER_SCRIPT.is_file():
            raise FileNotFoundError(WORKER_SCRIPT)
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.in_path = self.work_dir / "in.bin"
        self.out_path = self.work_dir / "out.bin"
        self.proc = subprocess.Popen(
            ["Rscript", "--vanilla", str(WORKER_SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=_r_env(),
        )
        self._err: collections.deque[str] = collections.deque(maxlen=80)
        threading.Thread(target=self._drain_stderr, daemon=True).start()
        self._wait_token("READY", timeout=ready_timeout)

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
                err = "\n".join(self._err)
                raise RuntimeError(f"mirt worker died (rc={self.proc.returncode}): {err[-800:]}")
            if time.perf_counter() - t0 > timeout:
                err = "\n".join(self._err)
                raise TimeoutError(f"mirt worker waited {timeout:.0f}s for {token}: {err[-800:]}")
            line = self.proc.stdout.readline()
            if not line:
                continue
            got = line.strip()
            if got == token:
                return
            if got.startswith("ERR"):
                err = "\n".join(self._err)
                raise RuntimeError(f"mirt worker {got}: {err[-800:]}")

    def fit_models(self, tasks: Sequence[Dict], *, timeout: float = 180.0) -> List[Dict]:
        if not tasks:
            return []
        if self.proc.poll() is not None:
            raise RuntimeError("mirt worker is not running")
        assert self.proc.stdin is not None
        write_fit_pack(self.in_path, tasks)
        self.proc.stdin.write("FITBIN\n")
        self.proc.stdin.write(f"{self.in_path}\n")
        self.proc.stdin.write(f"{self.out_path}\n")
        self.proc.stdin.flush()
        self._wait_token("DONE", timeout=timeout)
        return read_fit_pack(self.out_path)

    def close(self) -> None:
        if self.proc.poll() is not None:
            return
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
        except BrokenPipeError:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


_TLS_DAEMON: Optional[MirtDaemon] = None


def get_mirt_daemon() -> MirtDaemon:
    global _TLS_DAEMON
    if _TLS_DAEMON is None or _TLS_DAEMON.proc.poll() is not None:
        work = Path(tempfile.mkdtemp(prefix="scrm_r_mirt_w_"))
        _TLS_DAEMON = MirtDaemon(work)
        atexit.register(_TLS_DAEMON.close)
    return _TLS_DAEMON
