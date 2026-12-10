#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/env.sh"

sglang serve \
  --model-path "$MODEL_PATH" \
  --host 127.0.0.1 --port "$PORT" \
  --device npu --attention-backend ascend --tp-size "$TP_SIZE" \
  --schedule-policy shortest-prefill-first \
  --chunked-prefill-size 1024 --page-size 128 \
  --skip-server-warmup --disable-overlap-schedule --log-level info \
  "$@"
