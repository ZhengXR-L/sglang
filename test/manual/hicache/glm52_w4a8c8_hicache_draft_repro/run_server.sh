#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/env.sh"

sglang serve \
  --model-path "$MODEL_PATH" --trust-remote-code \
  --host 127.0.0.1 --port "$PORT" \
  --device npu --attention-backend ascend \
  --tp-size "$TP_SIZE" \
  --quantization modelslim \
  --disable-decode-cuda-graph --disable-prefill-cuda-graph \
  --mem-fraction-static "$MEM_FRACTION_STATIC" --max-total-tokens "$MAX_TOTAL_TOKENS" \
  --page-size "$PAGE_SIZE" \
  --speculative-algorithm NEXTN \
  --enable-hierarchical-cache --hicache-io-backend kernel_ascend \
  --hicache-mem-layout page_first_kv_split \
  --hicache-ratio "$HICACHE_RATIO" &
SERVER_PID=$!
trap 'kill -TERM "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; exit 143' TERM INT
wait "$SERVER_PID"
