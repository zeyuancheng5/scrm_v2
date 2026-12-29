"""Numeric backend selection for the four estimators — one place, three choices.

The estimators have exactly three ways to run the same EM algorithm:

    numba      the default.  numba-JIT compiled kernels (``@njit``) in
               ``estimators/*/lik_fast.py``.  Pure Python + numba, no compiler
               needed at install time, results reproducible on any machine that
               has the same pinned numba version.
    native-c   the C kernel in ``scrm_pkg/native/libscrm_native.*``, built on the
               server with ``./build_native.sh``.  ~1.2-1.6x faster on narrow
               designs, ~1.0-1.1x on wide ones (see NATIVE_BACKEND.md).
    numpy      no numba, no C: plain numpy loops.  Slow (roughly an order of
               magnitude), kept as an escape hatch for hosts where numba cannot
               be installed at all.

Why this module exists
----------------------
Before, the choice was one environment variable (``SIM2_NATIVE=0/1``) and the
"python" label silently meant "numba if importable, plain numpy otherwise".  On
a server where numba fails to install, that silently turned a 40-minute run into
a 7-hour run with no warning.  Now:

* ``--backend numba|native-c|numpy|auto`` is a real command-line switch;
* the *effective* backend is resolved and printed before any fitting starts;
* asking for a backend that is not available is a hard error, not a fallback;
* the effective backend goes into the protocol id, so a resumed run cannot mix
  two engines and every result table records which one produced it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

CHOICES = ("auto", "numba", "native-c", "numpy")
_ENV_KEY = "SIM2_BACKEND"
_LEGACY_KEY = "SIM2_NATIVE"


def _legacy_request() -> Optional[str]:
    """Translate the old ``SIM2_NATIVE`` switch into a backend name."""
    import os

    v = str(os.environ.get(_LEGACY_KEY, "")).strip().lower()
    if v in ("", "auto"):
        return None
    if v in ("0", "false", "no"):
        return "auto"          # legacy "off" = let auto pick
    return "native-c"


def requested() -> str:
    """What the user asked for, without checking whether it is available."""
    import os

    v = str(os.environ.get(_ENV_KEY, "")).strip().lower()
    if v in CHOICES:
        return v
    if v:
        raise SystemExit(
            f"unknown backend {v!r}; choose from {', '.join(CHOICES)}"
        )
    legacy = _legacy_request()
    return legacy if legacy else "auto"


# --- numba availability, measured ONCE and never re-read afterwards -----------
# ``enforce("numpy")`` patches ``_HAS_NUMBA`` inside the estimator modules.  If the
# detector read that patched value back, the second call would conclude "numba is
# missing" and never be able to switch back.  So probe the numba *package* once,
# remember the answer, and remember whether the shell had already disabled JIT.
_NUMBA_PROBE: Optional[Dict[str, Any]] = None


def _numba_probe() -> Dict[str, Any]:
    global _NUMBA_PROBE
    if _NUMBA_PROBE is None:
        import os

        env_disabled = str(os.environ.get("NUMBA_DISABLE_JIT", "0")).strip().lower()
        env_disabled = env_disabled not in ("", "0", "false", "no")
        try:
            import numba

            _NUMBA_PROBE = {
                "importable": True,
                "version": numba.__version__,
                "env_disabled_at_start": env_disabled,
                "error": None,
            }
        except Exception as exc:           # noqa: BLE001
            _NUMBA_PROBE = {
                "importable": False,
                "version": None,
                "env_disabled_at_start": env_disabled,
                "error": f"{type(exc).__name__}: {exc}",
            }
    return _NUMBA_PROBE


def _numba_info() -> Dict[str, Any]:
    """Can numba actually be used?  Independent of any patch we applied."""
    p = _numba_probe()
    return {
        "available": bool(p["importable"]) and not bool(p["env_disabled_at_start"]),
        "version": p["version"],
        "error": p["error"],
        "env_disabled_at_start": p["env_disabled_at_start"],
    }


def _native_info() -> Dict[str, Any]:
    # ``native`` lives inside the vendored ``scrm_pkg``; that directory is only on
    # ``sys.path`` after ``paths`` has been imported.  A bare CLI probe (e.g.
    # ``python -m sim2.summarize`` before ``paths`` runs) would otherwise report
    # "C 不可用" on a machine where the library is perfectly loadable.
    try:
        import paths  # noqa: F401
    except Exception:  # noqa: BLE001
        pass
    try:
        from native.native_backend import LIB_PATH
        from native.shim import native_available

        ok = bool(native_available())
        return {"available": ok, "path": str(LIB_PATH)}
    except Exception as exc:               # noqa: BLE001
        return {"available": False, "path": None, "error": f"{type(exc).__name__}: {exc}"}


def resolve(req: Optional[str] = None, *, strict: bool = True) -> Dict[str, Any]:
    """Resolve the requested backend into the one that will actually run.

    ``strict=True`` (the default for a real run) raises instead of silently
    downgrading.  ``strict=False`` is for reporting tools that must keep working
    even when the C library is missing.
    """
    req = (req or requested()).lower()
    if req not in CHOICES:
        raise SystemExit(f"unknown backend {req!r}; choose from {', '.join(CHOICES)}")

    nb = _numba_info()
    nc = _native_info()

    if req == "numba":
        if not nb["available"] and strict:
            raise SystemExit(
                "后端 numba 不可用：" + nb.get("error", "estimators 报告 _HAS_NUMBA=False") +
                "\n  装回来： .venv/bin/python -m pip install -r requirements.txt" +
                "\n  或改用： --backend numpy（慢约一个数量级） / --backend native-c"
            )
        eff = "numba" if nb["available"] else "numpy"
        reason = "用户指定 numba" if nb["available"] else "用户指定 numba 但不可用，降级 numpy"
    elif req == "numpy":
        eff = "numpy"
        reason = "用户指定纯 numpy（无 numba、无 C）"
    elif req == "native-c":
        if not nc["available"] and strict:
            raise SystemExit(
                "后端 native-c 不可用：加载不到 " + str(nc.get("path") or "scrm_pkg/native/libscrm_native.*") +
                "\n  先编译： ./build_native.sh" +
                "\n  或改用： --backend numba（默认，不需要编译器）"
            )
        eff = "native-c" if nc["available"] else "numba" if nb["available"] else "numpy"
        reason = "用户指定 C 内核" if nc["available"] else "C 不可用，降级"
    else:  # auto
        if nb["available"]:
            eff, reason = "numba", "auto：默认用 numba（确定、不需要编译器）"
        elif nc["available"]:
            eff, reason = "native-c", "auto：numba 不可用，改用 C 内核"
        else:
            eff, reason = "numpy", "auto：C 与 numba 都不可用，只能纯 numpy"

    return {
        "requested": req,
        "effective": eff,
        "reason": reason,
        "numba": nb,
        "native": nc,
    }


def apply(req: Optional[str] = None, *, strict: bool = True) -> Dict[str, Any]:
    """Resolve, then push the decision into the environment for child processes.

    ``sim2.fit`` uses a spawn pool, so every worker re-imports ``protocol_sim2``
    and must read the same decision from the environment.  Setting it here (in the
    parent, before the pool starts) is what keeps all workers on one engine.
    """
    import os

    info = resolve(req, strict=strict)
    os.environ[_ENV_KEY] = info["effective"]
    # keep the legacy switch consistent so vendored code that still looks at it
    # does not disagree with us
    os.environ[_LEGACY_KEY] = "1" if info["effective"] == "native-c" else "0"
    enforce(info["effective"])
    return info


def protocol_tag() -> str:
    """The backend name that goes into ``PROTOCOL_ID`` and every result record.

    Read straight from the environment so a spawned worker gets the same answer
    as its parent without re-detecting (and without the risk of disagreeing).
    """
    import os

    v = str(os.environ.get(_ENV_KEY, "")).strip().lower()
    if v in ("numba", "native-c", "numpy"):
        return v
    legacy = str(os.environ.get(_LEGACY_KEY, "0")).strip().lower()
    return "native-c" if legacy not in ("", "0", "false", "no") else "numba"


def describe(info: Dict[str, Any]) -> str:
    """One-line, human-readable summary for logs and reports."""
    nb, nc = info["numba"], info["native"]
    return (
        f"backend={info['effective']}（请求 {info['requested']}；{info['reason']}）"
        f"  numba={'有 ' + str(nb['version']) if nb.get('available') else '无'}"
        f"  C内核={'可加载' if nc.get('available') else '不可用'}"
    )


# Modules that switch on ``_HAS_NUMBA`` inside function bodies, so patching the
# module attribute at runtime really does change the code path.
_NUMBA_AWARE_MODULES = (
    "estimators.scrm_r.fit",
    "estimators.scrm_r.lik_fast",
    "estimators.scrm_h.estep",
    "estimators.scrm_h.lik_fast",
)


def enforce(effective: str) -> None:
    """Make the estimator modules agree with the resolved backend.

    ``numpy`` needs numba switched off in two places: the environment (so spawned
    workers never JIT anything) and the already-imported modules (the parent
    process imported them before we knew the user's choice).  For the other two
    backends we make sure ``NUMBA_DISABLE_JIT`` is *not* set -- a stray value
    inherited from the shell would otherwise silently de-optimise the numba path.

    注意：``fastmath=True`` 允许 numba 重排浮点运算，所以 ``numpy`` 档与
    ``numba`` 档在最后几位可能不同。这正是后端要写进协议标识的原因——同一批
    结果必须全程同一个引擎，不允许混用。
    """
    import os
    import sys

    probe = _numba_probe()
    use_numba = effective != "numpy" and bool(probe["importable"]) \
        and not bool(probe["env_disabled_at_start"])

    if not use_numba:
        os.environ["NUMBA_DISABLE_JIT"] = "1"
    else:
        os.environ.pop("NUMBA_DISABLE_JIT", None)

    for name in _NUMBA_AWARE_MODULES:
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "_HAS_NUMBA"):
            setattr(mod, "_HAS_NUMBA", use_numba)
