#!/usr/bin/env bash
# 启动一次 coalesce 模式服务。四个被测参数从环境变量读取（由 run_test.sh 按阶段导出），
# 单独调试时可前置变量覆盖，例如：
#   FILL_RATIO=0.1 STALL_TICKS=10 TTFT_TICKS=200 KV_HIGH_WATERMARK=0.9 bash run_server.sh
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/env.sh"

: "${FILL_RATIO:?FILL_RATIO must be set}"
: "${STALL_TICKS:?STALL_TICKS must be set}"
: "${TTFT_TICKS:?TTFT_TICKS must be set}"
: "${KV_HIGH_WATERMARK:?KV_HIGH_WATERMARK must be set}"

# 950DT 等平台：decode NPU graph 捕获与 DP attention 集合通信存在死锁（两 rank 互相等待，
# HCCL socket 超时后互杀），需要时置 DISABLE_DECODE_GRAPH=1 关闭 decode graph。
EXTRA_ARGS=()
if [[ "${DISABLE_DECODE_GRAPH:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--disable-decode-cuda-graph)
fi

python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --host 127.0.0.1 --port "$PORT" --trust-remote-code \
  --device npu --attention-backend ascend \
  --tp-size "$TP_SIZE" --attn-dp-size "$ATTN_DP_SIZE" \
  --chunked-prefill-size "$CHUNKED_PREFILL_SIZE" \
  --prefill-decode-interval "$PREFILL_DECODE_INTERVAL" \
  --max-running-requests "$MAX_RUNNING_REQUESTS" \
  --mem-fraction-static 0.85 \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
  --enable-prefill-delayer \
  --prefill-delayer-mode coalesce \
  --prefill-delayer-fill-ratio "$FILL_RATIO" \
  --prefill-delayer-stall-ticks "$STALL_TICKS" \
  --prefill-delayer-ttft-ticks "$TTFT_TICKS" \
  --prefill-delayer-kv-high-watermark "$KV_HIGH_WATERMARK" \
  --enable-metrics &
SERVER_PID=$!
trap 'kill -TERM "$SERVER_PID" 2>/dev/null || true' TERM INT
wait "$SERVER_PID"
