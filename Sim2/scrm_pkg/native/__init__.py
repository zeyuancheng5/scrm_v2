"""C 原生后端包（可选）。

Python 只做调用接口，E 步与 M 步的数值计算全部在 C 里完成。**默认不启用**：
只有显式设置环境变量 ``SIM2_NATIVE=1`` 并且编译产物存在时才会走这条路。

为什么必须默认关闭
------------------
9 个 κ 格、900 个 rep 的结果只有在**同一后端**下才互相可比。混用两种后端等于
给每个格子加一层与 κ 无关的数值噪声，而 κ 效应正是这项研究要量的东西。所以
后端是全局开关，不是逐任务的随机选择。
"""

from __future__ import annotations

from .shim import (
    NativeShim,
    backend_name,
    native_available,
    native_enabled,
    native_path,
    native_threads,
    resolve_backend,
)

__all__ = [
    "NativeShim",
    "backend_name",
    "native_available",
    "native_enabled",
    "native_path",
    "native_threads",
    "resolve_backend",
]
