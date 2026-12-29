#!/usr/bin/env bash
# Sim2 stage 1 — generate replications.
#
#   ./run_sim2_generate.sh                       # 4 structures x 9 cells x 100 reps
#   ./run_sim2_generate.sh --cells 7             # only KAPPA_CELLS index 7
#   ./run_sim2_generate.sh --no-resume           # regenerate from scratch
#   SIM2_WORKERS=40 ./run_sim2_generate.sh
#
# Data generation does not depend on the numeric backend (pure numpy sampling),
# so switching --backend never requires regenerating anything.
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
  # nproc 会被 OMP_NUM_THREADS 截断（coreutils 规定取二者较小值），上面刚把
  # OMP_NUM_THREADS 设成 1，必须用 env -u 摘掉再问核数，否则 192 核被判成 1 核。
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

WORKERS="${SIM2_WORKERS:-4}"
LOG="logs/generate_$(date +%Y%m%d_%H%M%S).log"
echo "[Sim2 gen] workers=$WORKERS log=$LOG"
{
  "$SIM2_PYTHON" -m sim2.generate --workers "$WORKERS" "$@"
} 2>&1 | tee "$LOG"
