#!/usr/bin/env bash
# 在 Ascend 主机上修改路径，或通过环境变量覆盖。
export MODEL_PATH="${MODEL_PATH:-/path/to/Qwen2.5-7B-Instruct}" # 需修改
export SGLANG_ROOT="${SGLANG_ROOT:-$(cd -- "$HERE/../../.." && pwd)}"
export KERNEL_PYTHON_PATH="${KERNEL_PYTHON_PATH:-}"
export ASCEND_ENV_SH="${ASCEND_ENV_SH:-/usr/local/Ascend/ascend-toolkit/set_env.sh}" # 需修改
export NPU_DEVICES="${NPU_DEVICES:-0}"
export PORT="${PORT:-30000}"
export STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-600}"
export REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-120}"
export TOKEN_ID="${TOKEN_ID:-100}"
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION="${SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION:-0}"
export ASCEND_USE_FIA="${ASCEND_USE_FIA:-0}"

set +u
source "$ASCEND_ENV_SH" || { set -u; return 1; }
set -u
export ASCEND_RT_VISIBLE_DEVICES="$NPU_DEVICES"
IFS=, read -r -a npu_ids <<< "$NPU_DEVICES"
export TP_SIZE="${#npu_ids[@]}"
export PYTHONPATH="$SGLANG_ROOT/python${KERNEL_PYTHON_PATH:+:$KERNEL_PYTHON_PATH}${PYTHONPATH:+:$PYTHONPATH}"
