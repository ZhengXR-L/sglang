#!/usr/bin/env bash
# 需修改为实际部署路径、版本和设备
export ROOT="${ROOT:-/home/lzx/dwdp-3ccea54f06}"  # 需修改
export REVISION="${REVISION:-3ccea54f06}"  # 需修改
export MODEL_PATH="${MODEL_PATH:-/home/lzx/Kimi-K3-5layers-W4A8-BF16-DWDP}"  # 需修改
export CANN_ENV="${CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}"  # 需修改
export NPU_DEVICES="${NPU_DEVICES:-12,13,14,15}"
export HOST="${HOST:-127.0.0.1}"
export BASE_PORT="${BASE_PORT:-32100}"
export TIMEOUT="${TIMEOUT:-900}"
export LENGTHS="${LENGTHS:-32,128,512}"
export NEW_TOKENS="${NEW_TOKENS:-8}"
set +eu
source "$CANN_ENV" || exit 1
set -eu
export ASCEND_MF_STORE_URL="${ASCEND_MF_STORE_URL:-tcp://$HOST:$((BASE_PORT+50))}"
export ASCEND_MF_TRANSFER_PROTOCOL="${ASCEND_MF_TRANSFER_PROTOCOL:-sdma}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-768}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export SGLANG_ENABLE_FAST_INPUT_LOGPROBS="${SGLANG_ENABLE_FAST_INPUT_LOGPROBS:-0}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export SGLANG_EXTERNAL_MODEL_PACKAGE="${SGLANG_EXTERNAL_MODEL_PACKAGE:-k3_dwdp_overlay}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$MODEL_PATH:$ROOT/deps:$ROOT/python:${PYTHONPATH:-}"
IFS=, read -ra cards <<< "$NPU_DEVICES"
size=$((${#cards[@]} / 2))
((size >= 2 && size * 2 == ${#cards[@]})) || exit 2
case "${1:-}" in
    prefill) start=0 ;;
    decode) start=$size ;;
    *) start=-1 ;;
esac
if ((start >= 0)); then
    ASCEND_RT_VISIBLE_DEVICES=$(IFS=,; echo "${cards[*]:start:size}")
    export ASCEND_RT_VISIBLE_DEVICES
fi
export P_DWDP="${P_DWDP:-1}"
[[ "$P_DWDP" =~ ^[01]$ ]] || exit 2
[[ "$NPU_DEVICES" =~ ^[0-9]+(,[0-9]+)*$ ]] || exit 2
[[ $(printf '%s\n' "${cards[@]}" | sort -nu | wc -l) == ${#cards[@]} ]] || exit 2
export BASELINE="${BASELINE:-}"
