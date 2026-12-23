#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/env.sh"
algorithm=${1:?algorithm}
out=${2:?output}
port=$PORT
args=()
if [[ $algorithm != base ]]; then
    args+=(--enable-watermark --watermark-algorithm "$algorithm" --watermark-config "$out/$algorithm.json")
fi
if [[ $CASE == spec || $CASE == pdspec ]]; then
    args+=(--speculative-algorithm EAGLE3 --speculative-draft-model-path "$DRAFT_PATH"
           --speculative-num-steps "$SPEC_STEPS" --speculative-eagle-topk 1
           --speculative-num-draft-tokens "$((SPEC_STEPS + 1))")
fi
if [[ $CASE == pd || $CASE == pdspec ]]; then
    if [[ $ROLE == decode ]]; then port=$((PORT + 20)); fi
    args+=(--disaggregation-mode "$ROLE" --disaggregation-transfer-backend ascend
           --dist-init-addr "$HOST:$((port + 10))" --disaggregation-bootstrap-port "$((port + 2))")
fi
if [[ $CASE == greedy ]]; then
    args+=(--context-length 4096 --max-running-requests "$BATCH_SIZE")
else
    args+=(--context-length 2048 --max-running-requests 4 --max-total-tokens 8192
           --chunked-prefill-size 2048 --disable-radix-cache)
fi
sglang serve \
    --model-path "$MODEL_PATH" --host "$HOST" --port "$port" \
    --device npu --attention-backend ascend --sampling-backend pytorch \
    --disable-decode-cuda-graph --disable-prefill-cuda-graph \
    --mem-fraction-static "$MEM_FRACTION" --skip-server-warmup --random-seed "$SEED" \
    "${args[@]}" &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true' TERM INT
wait "$pid"
