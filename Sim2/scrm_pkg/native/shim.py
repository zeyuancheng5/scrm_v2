"""四个模型的「纯 Python 路径 / C 原生路径」切换器。

四个模型的差别只在三处，其余（E 步核、M 步目标与梯度、L-BFGS-B 选项、停机
判据、网格、tol）完全同源：

* ``SCRM``、``SCRM-Linear``、``2D-NRM`` 走 ``estimators.scrm_r.fit._em_loop_cached``，
  替换 ``fit.e_step_cached`` 与 ``fit._mstep_cached``；
* ``SCRM-h`` 走 ``estimators.scrm_h.em.fit_mml_em``，替换 ``em.e_step_cached``
  与 ``em.m_step_items``；
* 各自的 ``_get_free_bounds`` 来自不同模块。

开关
----
``SIM2_NATIVE`` 环境变量：

* 未设或为 ``0``：纯 Python 路径（默认，逐位可复现历史结果）；
* ``1``：C 原生路径，但编译产物不存在时**立即报错**，不静默回落——
  静默回落会让同一个 900 格的结果里混进两种后端，而外人从结果上看不出来。

``SIM2_NATIVE_THREADS``：C 端线程池大小，默认等于进程的 worker 数（通常 1）。
单进程 1 线程时 C 后端仍有收益：省掉 Python 逐题循环的解释器开销与对象分配。
"""

from __future__ import annotations

import contextlib
import os
from typing import Any, List, Optional

import numpy as np

import estimators.scrm_h.em as scrm_h_em
import estimators.scrm_h.mstep as scrm_h_mstep
import estimators.scrm_r.fit as scrm_r_fit
import estimators.scrm_r.mstep as scrm_r_mstep

FAMILIES = ("SCRM", "SCRM-h", "SCRM-Linear", "2D-NRM")


def native_enabled() -> bool:
    """Whether the run was asked to use the C backend."""
    return str(os.environ.get("SIM2_NATIVE", "0")).strip() not in ("", "0", "false", "False")


def native_threads() -> int:
    try:
        return max(1, int(os.environ.get("SIM2_NATIVE_THREADS", "1")))
    except ValueError:
        return 1


def native_available() -> bool:
    """True when a loadable shared object is present (does not imply enabled)."""
    try:
        from native.native_backend import LIB_PATH, _load_lib

        if not LIB_PATH.is_file():
            return False
        _load_lib(LIB_PATH)
        return True
    except Exception:  # noqa: BLE001
        return False


def backend_name() -> str:
    return "native-c" if native_enabled() else "python"


def resolve_backend(strict: bool = True) -> str:
    """Decide the backend for this process.

    ``strict=True`` raises when ``SIM2_NATIVE=1`` but no library is loadable, so a
    half-configured server run fails at start instead of quietly producing
    Python-path numbers labelled as native.
    """
    if not native_enabled():
        return "python"
    if native_available():
        return "native-c"
    msg = (
        "SIM2_NATIVE=1 但加载不到 C 后端。请先在服务器上编译：\n"
        "    ./build_native.sh\n"
        "编译产物应在 scrm_pkg/native/libscrm_native.so。\n"
        "或者把 SIM2_NATIVE 去掉，改回纯 Python 路径（两者不要混用）。"
    )
    if strict:
        raise RuntimeError(msg)
    print(f"[native] 警告：{msg}", flush=True)
    return "python"


class NativeShim:
    """把某一家族的 E 步与 M 步换成 C 原生实现（bundle 变了就重建会话）。"""

    def __init__(self, family: str, nthreads: int = 1, lib=None):
        if family not in FAMILIES:
            raise KeyError(f"unknown family {family!r}; have {FAMILIES}")
        from native.native_backend import NativeSession, _load_lib

        self.family = family
        self.nthreads = max(1, int(nthreads))
        self.lib = lib if lib is not None else _load_lib()
        self.bounds_fn = (
            scrm_h_mstep._get_free_bounds if family == "SCRM-h"
            else scrm_r_mstep._get_free_bounds
        )
        self.key = None
        self.sess: Optional[NativeSession] = None

    def _ensure(self, specs, bundles):
        from native.native_backend import NativeSession

        key = (len(specs), int(bundles[0].X.shape[0]), int(bundles[0].X.ctypes.data))
        if key != self.key:
            self.sess = NativeSession(
                specs, bundles, nthreads=self.nthreads, lib=self.lib,
                bounds_fn=self.bounds_fn,
            )
            self.key = key
        return self.sess

    # scrm_r 风格签名（SCRM / SCRM-Linear / 2D-NRM 共用）
    def e_step_r(self, specs, params, response_index, bundles, weight, th0=None, th1=None):
        return self._ensure(specs, bundles).e_step(params, response_index, weight)

    def m_step_r(self, specs, params, bundles, w, response_index, maxiter, th0=None, th1=None):
        return self._ensure(specs, bundles).m_step(params, w, response_index, maxiter=maxiter)

    # scrm_h 风格签名
    def e_step_h(self, specs, params, response_index, bundles, weight):
        return self._ensure(specs, bundles).e_step(params, response_index, weight)

    def m_step_h(self, specs, params, bundles, w, response_index, maxiter=12, th0=None, th1=None,
                 omega_ecm=True, method="lbfgs_free", *, num_threads=1, backend="serial"):
        del omega_ecm, method, num_threads, backend
        return self._ensure(specs, bundles).m_step(params, w, response_index, maxiter=maxiter)


@contextlib.contextmanager
def native_path(family: str, shim: Optional["NativeShim"]):
    """进入时替换对应模块的两个函数，退出时原样还回。"""
    saved: List[Any] = []
    if shim is not None:
        if family == "SCRM-h":
            saved = [scrm_h_em.e_step_cached, scrm_h_em.m_step_items]
            scrm_h_em.e_step_cached = shim.e_step_h
            scrm_h_em.m_step_items = shim.m_step_h
        else:
            saved = [scrm_r_fit.e_step_cached, scrm_r_fit._mstep_cached]
            scrm_r_fit.e_step_cached = shim.e_step_r
            scrm_r_fit._mstep_cached = shim.m_step_r
    try:
        yield
    finally:
        if shim is not None:
            if family == "SCRM-h":
                scrm_h_em.e_step_cached, scrm_h_em.m_step_items = saved
            else:
                scrm_r_fit.e_step_cached, scrm_r_fit._mstep_cached = saved
