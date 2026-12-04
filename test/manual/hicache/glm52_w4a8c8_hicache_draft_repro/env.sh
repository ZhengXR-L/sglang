#!/usr/bin/env bash
export MODEL_PATH="${MODEL_PATH:-/mnt/paas/weights/GLM-5.2-w4a8c8}" # 需修改
export SGLANG_ROOT="${SGLANG_ROOT:-/home/lzx/workspace/sglang}" # 需修改
export ASCEND_ENV="${ASCEND_ENV:-/usr/local/Ascend/ascend-toolkit/latest/set_env.sh}" # 需修改
export NPU_DEVICES="${NPU_DEVICES:-0,1,2,3,4,5,6,7}" # 需修改
export PORT="${PORT:-30000}"
export STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-1800}"
export REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-240}"
export MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.89}"
export PAGE_SIZE="${PAGE_SIZE:-128}"
export MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-4096}"
export HICACHE_RATIO="${HICACHE_RATIO:-4}"
export TRIALS="${TRIALS:-3}"
export PREFIX_TOKENS="${PREFIX_TOKENS:-3072}"
export FILLER_TOKENS="${FILLER_TOKENS:-3072}"
export FILLER_REQUESTS="${FILLER_REQUESTS:-2}"
export OUTPUT_TOKENS="${OUTPUT_TOKENS:-128}"
export MIN_HIT_FRACTION="${MIN_HIT_FRACTION:-0.75}"
export MIN_DROP="${MIN_DROP:-0.10}"
export MAX_BASELINE_DRIFT="${MAX_BASELINE_DRIFT:-0.05}"

set +u
source "$ASCEND_ENV" || return
set -u
export ASCEND_RT_VISIBLE_DEVICES="$NPU_DEVICES"
export PYTHONPATH="$SGLANG_ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
IFS=, read -r -a devices <<< "$NPU_DEVICES"
export TP_SIZE="${#devices[@]}"