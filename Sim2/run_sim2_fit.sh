#!/usr/bin/env bash
# Sim2 stage 2 — fit the seven models on every replication.
#
#   ./run_sim2_fit.sh                     # 3600 replications x 7 models = 25200 fits
#   ./run_sim2_fit.sh --cells 7 --reps 1  # one extrapolation cell, one rep
#   ./run_sim2_fit.sh --models SCRM SCRM-h
#   ./run_sim2_fit.sh --models NRM DI-2PL TF-GPCM   # R models only
#   ./run_sim2_fit.sh --backend native-c  # numeric kernel for the Python models
#   SIM2_WORKERS=40 ./run_sim2_fit.sh
#
# The three R models (NRM / DI-2PL / TF-GPCM) are fitted by mirt through a
# persistent Rscript per worker; see NATIVE_BACKEND.md and README_SERVER.md.
# --- environment, INLINED on purpose -------------------------------------------
# This package never calls `source`.  Everything it needs is set here, per script,
# so nothing can leak into (or break) your interactive shell.
SIM2_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$SIM2_ROOT"

_pick_python() {
  # Prefer the package venv, then any python3 on PATH that can already import numpy.
  if [ -x "$SIM2_ROOT/.venv/bin/python" ]; then
    echo "$SIM2_ROOT/.venv/bin/python"; return 0
  fi
  for cand in "$(command -v python3 2>/dev/null)" "$(command -v python 2>/dev/null)"; do
    [ -n "$cand" ] || continue
    if "$cand" -c "import numpy, scipy, pandas" >/dev/null 2>&1; then echo "$cand"; return 0; fi
  done
  echo ""
}
if [ -z "${SIM2_PYTHON:-}" ]; then
  SIM2_PYTHON="$(_pick_python)"
  if [ -z "$SIM2_PYTHON" ]; then
    echo "ERROR: 找不到可用 python（需要 numpy/scipy/pandas）。" >&2
    echo "       先跑一次： ./setup_ubuntu.sh          （建 .venv 并装依赖，只需一次）" >&2
    echo "       已经建好 .venv 的话，本脚本会自动用它，不需要 activate/source。" >&2
    exit 1
  fi
fi
export SIM2_PYTHON

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 \
       NUMBA_NUM_THREADS=1 MKL_DYNAMIC=FALSE KMP_BLOCKTIME=0 \
       KMP_AFFINITY=disabled OPENBLAS_MAIN_FREE=1
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$SIM2_ROOT/.numba_cache}"
mkdir -p "$NUMBA_CACHE_DIR" logs output/raw output/tables

if [ -z "${SIM2_WORKERS:-}" ]; then
  # nproc 会被 OMP_NUM_THREADS 截断（coreutils 规定取二者较小值），而上面刚把
  # OMP_NUM_THREADS 设成 1，所以必须先用 env -u 把它摘掉再问核数，否则 192 核会被
  # 误判成 1 核，全量就会用 1 个 worker 慢慢爬。
  SIM2_CPUS="$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc 2>/dev/null || echo 4)"
  if [ -r /sys/fs/cgroup/cpu.max ]; then
    read -r _SIM2_Q _SIM2_P < /sys/fs/cgroup/cpu.max || true
    if [ "${_SIM2_Q:-max}" != "max" ] && [ "${_SIM2_P:-0}" -gt 0 ] 2>/dev/null; then
      _SIM2_C=$(( _SIM2_Q / _SIM2_P ))
      [ "$_SIM2_C" -gt 0 ] && [ "$_SIM2_C" -lt "$SIM2_CPUS" ] && SIM2_CPUS="$_SIM2_C"
    fi
  fi
  export SIM2_DETECTED_CPUS="$SIM2_CPUS"
  if [ "$SIM2_CPUS" -gt 24 ]; then
    _SIM2_W=$(( SIM2_CPUS - 16 )); [ "$_SIM2_W" -gt 176 ] && _SIM2_W=176; [ "$_SIM2_W" -lt 1 ] && _SIM2_W=1
  elif [ "$SIM2_CPUS" -gt 6 ]; then
    _SIM2_W=$(( SIM2_CPUS - 2 ))
  else
    _SIM2_W=1
  fi
  export SIM2_WORKERS="$_SIM2_W"
fi
export PYTHONUNBUFFERED=1
# -------------------------------------------------------------------------------

set -euo pipefail

# --- 数值后端：由 Python 侧统一决定，这里不做判断 -----------------------------
# 三档可选，两种指定方式（优先命令行）：
#   ./run_sim2_fit.sh --backend numba      numba JIT（默认；不需要编译器）
#   ./run_sim2_fit.sh --backend native-c   用 C 内核（要先 ./build_native.sh）
#   ./run_sim2_fit.sh --backend numpy      纯 numpy（慢约一个数量级，兜底）
#   ./run_sim2_fit.sh --backend auto       优先 numba；numba 装不上才用 C（默认）
# 也可以 export SIM2_BACKEND=native-c 后直接跑（旧的 SIM2_NATIVE=0/1 仍有效）。
# 实际生效的后端会打印出来，并写进协议标识；全量必须全程同一个后端。
if [ -n "${SIM2_BACKEND:-}" ]; then
  echo "[Sim2 fit] 环境变量 SIM2_BACKEND=$SIM2_BACKEND"
elif [ -n "${SIM2_NATIVE:-}" ]; then
  echo "[Sim2 fit] 环境变量 SIM2_NATIVE=$SIM2_NATIVE（旧开关，等价于 --backend $([ "$SIM2_NATIVE" = "0" ] && echo auto || echo native-c)）"
fi

WORKERS="${SIM2_WORKERS:-4}"
LOG="logs/fit_$(date +%Y%m%d_%H%M%S).log"
echo "[Sim2 fit] workers=$WORKERS log=$LOG"
{
  "$SIM2_PYTHON" -m sim2.fit --workers "$WORKERS" "$@"
} 2>&1 | tee "$LOG"
