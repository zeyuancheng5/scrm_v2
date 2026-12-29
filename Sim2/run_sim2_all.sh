#!/usr/bin/env bash
# Sim2 — everything in order: generate -> fit -> summarize -> audit.
#
# Each stage is resumable, so re-running this after an interruption picks up where
# it stopped.  Useful on the server:
#
#   SIM2_WORKERS=40 nohup ./run_sim2_all.sh --backend native-c > logs/nohup_all.log 2>&1 &
#
# ``--backend numba|native-c|numpy|auto`` 会被自动只传给需要的两个阶段：
#   * generate  —— 不用传（数据生成是纯 numpy 抽样，跟数值内核无关）
#   * fit       —— 传（决定用哪个内核拟合）
#   * summarize —— 传（只汇总同一个内核跑出来的记录）
# 这样换后端不需要重新生成数据，也不会把两种内核的结果混到一张表里。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# split the incoming args: backend flags go to fit/summarize only
BK_ARGS=()
GEN_ARGS=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --backend)
      BK_ARGS+=("--backend" "${2:-}"); shift 2 ;;
    --backend=*)
      BK_ARGS+=("$1"); shift ;;
    *)
      GEN_ARGS+=("$1"); BK_ARGS+=("$1"); shift ;;
  esac
done

# 把后端选择显示在最上面：日志第一行就能看出这批结果用的哪个引擎。
BK="(未指定，按 auto 处理)"
_prev=""
for _a in "$@"; do
  if [ "$_prev" = "--backend" ]; then BK="$_a"; fi
  case "$_a" in --backend=*) BK="${_a#--backend=}";; esac
  _prev="$_a"
done
echo "########## backend = $BK ##########"

echo "########## 1/3 generate ##########"
"$ROOT/run_sim2_generate.sh" "${GEN_ARGS[@]+"${GEN_ARGS[@]}"}"

echo "########## 2/3 fit ##########"
"$ROOT/run_sim2_fit.sh" "${BK_ARGS[@]+"${BK_ARGS[@]}"}"

echo "########## 3/3 summarize ##########"
"$ROOT/run_sim2_summarize.sh" "${BK_ARGS[@]+"${BK_ARGS[@]}"}"

echo "########## done ##########"
"$ROOT/audit_results.sh" || true
