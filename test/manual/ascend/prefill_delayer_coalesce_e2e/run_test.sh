#!/usr/bin/env bash
# 评测主入口：三个阶段各起停一次服务，逐阶段判定四个 coalesce 参数是否生效。
# 用法: bash run_test.sh <output_dir>
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/env.sh"

OUT=${1:?usage: bash run_test.sh <output_dir>}
mkdir -p "$OUT"

trap 'echo "输出目录: $OUT"
echo "  汇总报告: $OUT/report.md"
for PDIR in "$OUT"/p_*; do
  echo "  $PDIR: server.log eval.log phase_result.json"
done' EXIT

# 阶段定义: 名称 fill_ratio stall_ticks ttft_ticks kv_high_watermark prompt_tokens 期望reasons(any-of)
# p_ticks: 小 stall/ttft 让 hold 快速释放；短 prompt 凑不满 fill，逼出 stall*/ttft 路径
# p_fill : fill_ratio=0.1 极易凑满，逼出 fill 路径
# p_kv   : 实测每 rank KV 容量 336640 token、负载峰值 usage≈0.03，水位必须低于负载用量
#          才能触发；0.003 ≈ 1010 token，低于单个 chunk(8192)，任何在途 prefill 都会越过
PHASES=(
  "p_ticks 0.9 2 5 0.9 300 stall,ttft,stall_unaligned"
  "p_fill  0.1 10 200 0.9 3000 fill"
  "p_kv    0.9 10 200 0.003 1000 kv_high"
)

FAILED_PHASES=()

# 可用 ONLY_PHASE=p_fill 只跑单个阶段；结果目录若复用，report.py 会汇总已有各阶段结果
ONLY_PHASE="${ONLY_PHASE:-}"

cleanup_stale() {
  # 清理本测试的残留进程：TERM 后强制 KILL（优雅退出可能拖住内部端口与 HBM 释放），
  # 再等健康检查消失。按端口/进程名过滤，避免误伤其他任务。
  pkill -f "sglang.launch_server.*--port $PORT" 2>/dev/null || true
  pkill -f "sglang serve" 2>/dev/null || true
  pkill -f "sglang::" 2>/dev/null || true
  sleep 3
  pkill -9 -f "sglang.launch_server.*--port $PORT" 2>/dev/null || true
  pkill -9 -f "sglang serve" 2>/dev/null || true
  pkill -9 -f "sglang::" 2>/dev/null || true
  for _ in $(seq 1 60); do
    curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1 || { sleep 5; return 0; }
    sleep 1
  done
}

for PH in "${PHASES[@]}"; do
  read -r NAME FILL STALL TTFT KV PROMPT EXPECT <<< "$PH"
  if [[ -n "$ONLY_PHASE" && "$NAME" != "$ONLY_PHASE" ]]; then continue; fi
  PDIR="$OUT/$NAME"
  mkdir -p "$PDIR"
  export FILL_RATIO="$FILL" STALL_TICKS="$STALL" TTFT_TICKS="$TTFT" KV_HIGH_WATERMARK="$KV"
  echo "=== [phase $NAME] fill_ratio=$FILL stall_ticks=$STALL ttft_ticks=$TTFT kv=$KV prompt_tokens=$PROMPT ==="

  cleanup_stale  # 上阶段残留会占住内部端口（如 30234），起服前必须清干净
  bash "$HERE/run_server.sh" > "$PDIR/server.log" 2>&1 &
  SERVER_PID=$!

  READY=0
  for _ in $(seq 1 "$STARTUP_TIMEOUT"); do
    if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then READY=1; break; fi
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 1
  done

  RC=0
  if [[ "$READY" != 1 ]]; then
    echo "[phase $NAME] server not ready, see $PDIR/server.log"
    RC=1
  else
    set +e
    python3 -u "$HERE/run_case.py" \
      --base-url "http://127.0.0.1:$PORT" \
      --phase "$NAME" --output-dir "$PDIR" \
      --server-log "$PDIR/server.log" \
      --fill-ratio "$FILL" --stall-ticks "$STALL" --ttft-ticks "$TTFT" \
      --kv-high-watermark "$KV" --prompt-tokens "$PROMPT" \
      --expect-reasons "$EXPECT" \
      --num-waves "$NUM_WAVES" --wave-concurrency "$WAVE_CONCURRENCY" \
      --wave-interval-sec "$WAVE_INTERVAL_SEC" --max-new-tokens "$MAX_NEW_TOKENS" \
      2>&1 | tee "$PDIR/eval.log"
    RC=${PIPESTATUS[0]}
    set -e
  fi

  kill -TERM "$SERVER_PID" 2>/dev/null || true
  sleep 5
  kill -9 "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  cleanup_stale

  if [[ "$RC" != 0 ]]; then FAILED_PHASES+=("$NAME"); fi
done

python3 -u "$HERE/report.py" "$OUT" 2>&1 | tee "$OUT/report.log"

if [[ ${#FAILED_PHASES[@]} -ne 0 ]]; then
  echo "FAILED phases: ${FAILED_PHASES[*]}"
  exit 1
fi
echo "ALL PHASES PASSED"
