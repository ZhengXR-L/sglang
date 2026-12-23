#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export CASE="${CASE:-normal}"
export ALGORITHMS="${ALGORITHMS:-gumbel synthid}"
export SGLANG_ROOT="${SGLANG_ROOT:-$(cd "$HERE/../../../.." && pwd)}"
export CODE_REVISION="${CODE_REVISION:-$(git -C "$SGLANG_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)}"
export MODEL_PATH="${MODEL_PATH:-/mnt/paas/weights/Qwen3-8B}"  # 需修改
export DRAFT_PATH="${DRAFT_PATH:-/mnt/paas/weights/Qwen3-8B_eagle3}"  # 需修改
export DATA_DIR="${DATA_DIR:-/home/lzx/dataset/gsm8k}"  # 需修改
export CANN_ENV="${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/latest/set_env.sh}"  # 需修改
export NPU_DEVICES="${NPU_DEVICES:-14,15}"  # 需修改
export HOST="${HOST:-127.0.0.1}"
export PORT="${PORT:-41900}"
export STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-600}"
export REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-300}"
export STOP_TIMEOUT="${STOP_TIMEOUT:-30}"
export MEM_FRACTION="${MEM_FRACTION:-0.52}"
export MAX_TOKENS="${MAX_TOKENS:-1024}"
export PROMPT="${PROMPT:-Write a long, varied field guide to urban trees. Include many species, observations, and practical examples.}"
export TEMPERATURE="${TEMPERATURE:-1.0}"
export TOP_P="${TOP_P:-0.95}"
export TOP_K="${TOP_K:-20}"
export SEED="${SEED:-1234}"
export SPEC_STEPS="${SPEC_STEPS:-3}"
export KEY_A="${KEY_A:-0123456789abcdef}"
export KEY_B="${KEY_B:-fedcba9876543210}"
export WINDOW="${WINDOW:-3}"
export SYNTH_KEYS="${SYNTH_KEYS:-30}"
export NGRAM_LEN="${NGRAM_LEN:-3}"
export CANDIDATES="${CANDIDATES:-128}"
export HISTORY="${HISTORY:-64}"
export GREEDY_COUNT="${GREEDY_COUNT:-16}"
export BATCH_SIZE="${BATCH_SIZE:-8}"
export GREEDY_SHOTS="${GREEDY_SHOTS:-8}"
export GREEDY_TOKENS="${GREEDY_TOKENS:-512}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-768}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:False}"
export SGLANG_HOST_IP="${SGLANG_HOST_IP:-$HOST}"
export ASCEND_MF_TRANSFER_PROTOCOL="${ASCEND_MF_TRANSFER_PROTOCOL:-sdma}"
export GSM8K_MODEL_PATH="${GSM8K_MODEL_PATH:-$MODEL_PATH}"
export GSM8K_NUM_QUESTIONS="${GSM8K_NUM_QUESTIONS:-200}"
export GSM8K_NUM_SHOTS="${GSM8K_NUM_SHOTS:-8}"
export GSM8K_ACCURACY="${GSM8K_ACCURACY:-}"
export GSM8K_ALGORITHM="${GSM8K_ALGORITHM:-gumbel}"
export GSM8K_CONFIG="${GSM8K_CONFIG:-}"
set +u
source "$CANN_ENV" || return 1
set -u
export PYTHONPATH="$SGLANG_ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
IFS=, read -ra cards <<< "$NPU_DEVICES"
export ASCEND_RT_VISIBLE_DEVICES="${cards[0]}"
if [[ ${ROLE:-} == decode ]]; then
    export ASCEND_RT_VISIBLE_DEVICES="${cards[1]}"
fi
export ASCEND_MF_STORE_URL="tcp://$HOST:$((PORT + 50))"
