"""C 原生后端的 Python 接口层（Python 只做调用，数值全在 C 里算）。

两个与既有实现可直接互换的入口：

    NativeSession(specs, bundles).e_step(params, response_index, weight) -> (w, ll)
    NativeSession(specs, bundles).m_step(params, w, response_index, maxiter) -> [beta]

设计要点（为什么这么切分）：

* E 步整个搬到 C：逐题 log-softmax 与 ``fit.py::_softmax_logp_obs`` 逐句同序，
  实测 w 差 ≤2e-15、对数似然差 ≤3e-11。
* M 步**只搬数值核**（Nku 聚合、obs、−Q 与梯度），驱动仍是 scipy 的 L-BFGS-B，
  因为现有实现的内层 maxiter=50 在 13/14 道题上都是**打到迭代上限**才停
  （实测 nfev=54–60），即 M 步是被截断的 partial M-step，落点由 L-BFGS-B 的
  迭代轨迹决定、不是由最优点决定。换任何别的优化器都会偏离，所以只能保留原驱动。
* 按题目开线程：ctypes 调用 CDLL 时 Python 会释放 GIL，所以各题的 scipy + C 核
  能真正并行；每道题的算法与串行时一模一样。
"""
from __future__ import annotations

import ctypes
import inspect
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy import optimize as optim

from estimators.scrm_r import mstep as mstep_r
from estimators.scrm_r.mstep import mstep_one
from estimators.scrm_r.reparam import build_freemap

def _default_lib_path() -> Path:
    """Pick the shared object for this platform, honouring an explicit override.

    ``SIM2_NATIVE_LIB`` wins if set (absolute or relative to this directory).
    Otherwise: ``libscrm_native.so`` on Linux, ``.dylib`` on macOS.  The Linux case
    is the one that matters for the server build; the macOS name is kept so this
    works on the machine where the package was prepared.
    """
    here = Path(__file__).resolve().parent
    env = os.environ.get("SIM2_NATIVE_LIB", "").strip()
    if env:
        # An explicit path is authoritative: if it is wrong we must fail loudly
        # rather than silently load some other shared object.
        p = Path(env)
        return p if p.is_absolute() else here / p
    candidates: list[Path] = []
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    candidates.append(here / f"libscrm_native{suffix}")
    # Fall back to the other suffix rather than failing with a confusing message.
    candidates.append(here / f"libscrm_native{'.so' if suffix == '.dylib' else '.dylib'}")
    for c in candidates:
        if c.is_file():
            return c
    return candidates[0]


LIB_PATH = _default_lib_path()
_BIG = 1e300


def _load_lib(path: Path = LIB_PATH) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.nativePoolInit.argtypes = [ctypes.c_int]
    lib.nativePoolInit.restype = ctypes.c_int
    lib.nativeThreads.argtypes = []
    lib.nativeThreads.restype = ctypes.c_int
    lib.nativeEStep.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_double), ctypes.c_int,
    ]
    lib.nativeEStep.restype = ctypes.c_int
    lib.nativeFinalize.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.c_int,
    ]
    lib.nativeFinalize.restype = ctypes.c_double
    lib.nativeMStepPrep.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.nativeMStepPrep.restype = ctypes.c_int
    lib.nativeQgrad.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.nativeQgrad.restype = ctypes.c_int
    lib.nativeQEvalU.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.nativeQEvalU.restype = ctypes.c_int
    return lib


_D = ctypes.POINTER(ctypes.c_double)
_I64 = ctypes.POINTER(ctypes.c_int64)


def _dp(a: np.ndarray) -> _D:
    return a.ctypes.data_as(_D)


def _dp64(a: np.ndarray) -> _I64:
    return a.ctypes.data_as(_I64)


def _ptr_array(arrays: Sequence[np.ndarray]) -> Any:
    return (ctypes.c_void_p * len(arrays))(*[a.ctypes.data for a in arrays])


def _dp_int32(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _int_array(values: Sequence[int]) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(values, dtype=np.int32))


def _wants_u(fmap: Any) -> bool:
    """AR/AC/RhoEpsS/Tree 型 fmap 的 chain_grad 需要 (g, u)；FreeMap 只要 (g)。"""
    try:
        return len(inspect.signature(fmap.chain_grad).parameters) >= 2
    except (TypeError, ValueError):
        return False


def _nfree_of(fmap: Any) -> int:
    nf = getattr(fmap, "n_free", None)
    if nf is not None:
        return int(nf)
    return int(np.asarray(fmap.free_idx).size)


class NativeSession:
    """为固定的 (specs, bundles) 准备调用 C 所需的全部元数据。"""

    def __init__(self, specs: Sequence[Any], bundles: Sequence[Any], *,
                 nthreads: int = 0, lib: Optional[ctypes.CDLL] = None,
                 bounds_fn: Optional[Any] = None):
        self.lib = lib if lib is not None else _load_lib()
        want = int(nthreads) if nthreads and nthreads > 0 else 1
        self.nthreads = int(self.lib.nativePoolInit(want))
        self.mthreads = max(1, self.nthreads)
        self.specs = list(specs)
        self.bundles = list(bundles)
        self.N = len(self.specs)
        self.K = int(bundles[0].X.shape[0])
        self.Sarr = _int_array([sp.S for sp in self.specs])
        self.Rarr = _int_array([int(sp.n_params) for sp in self.specs])
        self.maxS = int(max(sp.S for sp in self.specs))
        self.unsupported = [bool(getattr(sp, "design_depends_on_beta", False))
                            or float(getattr(sp, "r_soft_lambda", 0.0)) > 0.0
                            for sp in self.specs]
        self._X = [np.ascontiguousarray(b.X, dtype=np.float64) for b in self.bundles]
        self._off = [np.ascontiguousarray(b.offset, dtype=np.float64) for b in self.bundles]
        self._fmaps = [sp.build_freemap() if hasattr(sp, "build_freemap") else build_freemap(sp)
                       for sp in self.specs]
        get_bounds = bounds_fn if bounds_fn is not None else mstep_r._get_free_bounds
        self._bounds = [get_bounds(sp, fm) for sp, fm in zip(self.specs, self._fmaps)]
        self._wants_u = [_wants_u(fm) for fm in self._fmaps]
        # M 步用：β = c + A u 的 A 与 c，以及一次调用所需的 work 缓冲
        self._A_list: List[np.ndarray] = []
        self._c_list: List[np.ndarray] = []
        self._work: List[np.ndarray] = []
        for sp, fm in zip(self.specs, self._fmaps):
            nf = _nfree_of(fm)
            R = int(sp.n_params)
            c0 = np.ascontiguousarray(np.asarray(fm.embed(np.zeros(nf)), dtype=np.float64))
            A = np.zeros((R, nf), dtype=np.float64)
            for j in range(nf):
                e = np.zeros(nf)
                e[j] = 1.0
                A[:, j] = np.asarray(fm.embed(e), dtype=np.float64) - c0
            self._A_list.append(np.ascontiguousarray(A))
            self._c_list.append(c0)
            self._work.append(np.zeros(2 * R + self.K * int(sp.S), dtype=np.float64))

        # M 步核缓冲（每题 K*S + K + R）
        self._bufs = [dict(
            Nku=np.zeros(self.K * int(sp.S), dtype=np.float64),
            W=np.zeros(self.K, dtype=np.float64),
            obs=np.zeros(int(sp.n_params), dtype=np.float64),
            pbuf=np.zeros(self.K * int(sp.S), dtype=np.float64),
        ) for sp in self.specs]
        self.stats: Dict[str, int] = {"e_native": 0, "e_fallback": 0,
                                      "m_native_items": 0, "m_fallback_items": 0}
        self._pool = (ThreadPoolExecutor(max_workers=self.mthreads)
                      if self.mthreads > 1 else None)
        # 固定部分的 ctypes 指针只转换一次（每次调用只变 u 与 g）
        self._Xp = [_dp(a) for a in self._X]
        self._offp = [_dp(a) for a in self._off]
        self._Ap = [_dp(a) for a in self._A_list]
        self._cp = [_dp(a) for a in self._c_list]
        self._workp = [_dp(a) for a in self._work]
        self._Nkup = [_dp(b["Nku"]) for b in self._bufs]
        self._Wp = [_dp(b["W"]) for b in self._bufs]
        self._obsp = [_dp(b["obs"]) for b in self._bufs]
        self._pbufp = [_dp(b["pbuf"]) for b in self._bufs]

    # ------------------------------------------------------------------ #
    def e_step(self, params: Sequence[np.ndarray], response_index: np.ndarray,
               weight: np.ndarray) -> tuple[np.ndarray, float]:
        P = int(response_index.shape[0])
        K = self.K
        if getattr(self, "_respp", None) is None or self._resp_src is not response_index:
            self._resp_arrays = [np.ascontiguousarray(response_index[:, i], dtype=np.int64)
                                 for i in range(self.N)]
            self._respp = _ptr_array(self._resp_arrays)
            self._resp_src = response_index
        beta = [np.ascontiguousarray(p, dtype=np.float64) for p in params]
        itemsum = np.zeros((K, P), dtype=np.float64)
        rc = self.lib.nativeEStep(
            self.N, K, self.maxS, P,
            self.Sarr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            self.Rarr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            _ptr_array(self._X), _ptr_array(self._off), _ptr_array(beta), self._respp,
            _dp(itemsum), self.nthreads)
        if rc != 0:
            raise RuntimeError(f"nativeEStep failed rc={rc}")
        logw = np.log(np.maximum(np.asarray(weight, dtype=np.float64), 1e-300))
        w = np.zeros((K, P), dtype=np.float64)
        lse = np.zeros(P, dtype=np.float64)
        ll = float(self.lib.nativeFinalize(K, P, _dp(itemsum), _dp(logw), _dp(w), _dp(lse),
                                           self.nthreads))
        self.stats["e_native"] += 1
        return w, ll

    # ------------------------------------------------------------------ #
    def _mstep_item(self, i: int, params_i: np.ndarray, w: np.ndarray,
                    resp_i: np.ndarray, maxiter: int) -> np.ndarray:
        sp = self.specs[i]
        K, S, R, P = self.K, int(sp.S), int(sp.n_params), int(w.shape[1])
        X, off = self._X[i], self._off[i]
        buf = self._bufs[i]
        Nku, W, obs, pbuf = buf["Nku"], buf["W"], buf["obs"], buf["pbuf"]
        self.lib.nativeMStepPrep(K, S, R, P, self._Xp[i], self._wp,
                                 self._permp[i], self._gstartp[i],
                                 self._Nkup[i], self._Wp[i], self._obsp[i])

        fmap = self._fmaps[i]
        nf = _nfree_of(fmap)
        R = int(sp.n_params)
        A, c0, work = self._A_list[i], self._c_list[i], self._work[i]
        u0 = np.ascontiguousarray(np.asarray(fmap.extract(params_i), dtype=np.float64))
        fo = ctypes.c_double(0.0)
        state = {"u": None, "q": None, "g": None}

        def _ensure(u_in):
            u = np.ascontiguousarray(np.asarray(u_in, dtype=np.float64))
            prev = state["u"]
            if prev is None or not np.array_equal(prev, u):
                g = np.zeros(nf, dtype=np.float64)
                self.lib.nativeQEvalU(K, S, R, nf, self._Ap[i], self._cp[i], _dp(u),
                                      self._Xp[i], self._offp[i], self._Nkup[i], self._Wp[i],
                                      self._obsp[i], ctypes.byref(fo), _dp(g), self._workp[i])
                state["u"] = u
                state["q"] = float(fo.value)
                state["g"] = g
            return state["q"], state["g"]

        def fun(u_in):
            return _ensure(u_in)[0]

        def jac(u_in):
            return _ensure(u_in)[1]

        res = optim.minimize(
            fun, u0, method="L-BFGS-B", jac=jac,
            bounds=self._bounds[i],
            options={"maxiter": int(maxiter), "maxfun": max(20, 3 * int(maxiter)),
                     "ftol": 1e-10, "gtol": 1e-5},
        )
        beta = fmap.embed(np.asarray(res.x, dtype=np.float64))
        if hasattr(sp, "normalize_params"):
            beta = sp.normalize_params(beta)
        self.stats["m_native_items"] += 1
        return beta

    def m_step(self, params: Sequence[np.ndarray], w: np.ndarray,
               response_index: np.ndarray, maxiter: int = 50) -> List[np.ndarray]:
        w = np.ascontiguousarray(w, dtype=np.float64)
        out: List[Optional[np.ndarray]] = [None] * self.N
        if getattr(self, "_resp_src", None) is not response_index:
            self._resp_arrays = [np.ascontiguousarray(response_index[:, i], dtype=np.int64)
                                 for i in range(self.N)]
            self._respp = _ptr_array(self._resp_arrays)
            self._resp_src = response_index
        self._resp_arrays = getattr(self, "_resp_arrays", None) or [
            np.ascontiguousarray(response_index[:, i], dtype=np.int64) for i in range(self.N)]
        resp = self._resp_arrays
        self._resp64p = [_dp64(a) for a in resp]
        self._wp = _dp(w)
        if getattr(self, "_perm_src", None) is not response_index:
            perms, gstarts = [], []
            for i in range(self.N):
                rr = np.asarray(resp[i], dtype=np.int64)
                order = np.argsort(rr, kind="stable")
                cnt = np.bincount(rr, minlength=int(self.specs[i].S))
                gs = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int32)
                perms.append(np.ascontiguousarray(order, dtype=np.int32))
                gstarts.append(np.ascontiguousarray(gs, dtype=np.int32))
            self._perm_arrays, self._gstart_arrays = perms, gstarts
            self._permp = [_dp_int32(a) for a in perms]
            self._gstartp = [_dp_int32(a) for a in gstarts]
            self._perm_src = response_index

        def _one(i: int):
            if self.unsupported[i]:
                self.stats["m_fallback_items"] += 1
                return mstep_one(self.specs[i], params[i], self.bundles[i], w, resp[i],
                                 maxiter=maxiter)
            return self._mstep_item(i, params[i], w, resp[i], maxiter)

        if self._pool is not None and self.N > 1:
            out = list(self._pool.map(_one, range(self.N)))
        else:
            out = [_one(i) for i in range(self.N)]
        return out  # type: ignore[return-value]
