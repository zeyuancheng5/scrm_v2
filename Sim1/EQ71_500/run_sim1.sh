#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
export NUMBA_CACHE_DIR="$PWD/.numba_cache"
mkdir -p logs .numba_cache
py="${SIM1_PYTHON:-.venv/bin/python}"
if [[ "${1:-}" == pack ]]; then
  "$py" -u run.py summary
  tar -czf Sim1_Fast500_results.tar.gz output tables manifest.txt six.csv logs
else
  exec "$py" -u run.py "${1:-check}" "${@:2}"
fi
