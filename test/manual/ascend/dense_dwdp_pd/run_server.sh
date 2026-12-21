#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/env.sh"
extra=()
case "$1" in
    prefill) offset=0; if ((P_DWDP)); then extra=(--dense-dwdp-size "$size"); fi ;;
    decode) offset=20 ;;
    *) exit 2 ;;
esac
port=$((BASE_PORT + offset))
echo "$1 devices=$ASCEND_RT_VISIBLE_DEVICES ${extra[*]}"
sglang serve --model-path "$MODEL_PATH" --quantization modelslim \
    --trust-remote-code --device npu --attention-backend ascend \
    --host "$HOST" --port "$port" --dist-init-addr "$HOST:$((port+10))" \
    --disaggregation-bootstrap-port "$((port+2))" --disaggregation-mode "$1" \
    --disaggregation-transfer-backend ascend --tp "$size" --ep "$size" \
    --moe-a2a-backend deepep --deepep-mode normal --moe-dense-tp-size 1 \
    --attn-dp-size "$size" --context-length 2048 --max-running-requests 4 \
    --max-total-tokens 8192 --chunked-prefill-size 2048 --mem-fraction-static 0.88 \
    --disable-decode-cuda-graph --disable-prefill-cuda-graph --disable-radix-cache \
    --skip-server-warmup --random-seed 1234 "${extra[@]}" &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' TERM INT
wait "$pid"
