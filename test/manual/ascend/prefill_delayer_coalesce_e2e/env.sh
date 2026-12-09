#!/usr/bin/env bash
# 唯一配置入口。按实际环境修改标记为「需修改」的默认值。

export MODEL_PATH="${MODEL_PATH:-/mnt/paas/weights/Qwen3-8B}"   # 需修改：模型权重目录
export SGLANG_ROOT="${SGLANG_ROOT:-/home/lzx/workspace/sglang}"                           # 可选：sglang 源码根目录；pip 安装则留空
export NPU_DEVICES="${NPU_DEVICES:-0,1}"                        # 需修改：空闲物理卡 ID 列表（tp2 需要 2 个 die）

export PORT="${PORT:-30000}"
export TP_SIZE="${TP_SIZE:-2}"
export ATTN_DP_SIZE="${ATTN_DP_SIZE:-2}"                        # coalesce 的目标形态；环境不支持时改 1（见 README 已知限制）
export CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-16384}"    # attn-dp>1 时会被按 DP 平分到每 rank
export PREFILL_DECODE_INTERVAL="${PREFILL_DECODE_INTERVAL:-4}"  # coalesce 模式下由 delayer 接管
export MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-32}"

# 负载波形：多波并发长请求，制造 decode + prefill 交叠
export NUM_WAVES="${NUM_WAVES:-4}"
export WAVE_CONCURRENCY="${WAVE_CONCURRENCY:-4}"
export WAVE_INTERVAL_SEC="${WAVE_INTERVAL_SEC:-5}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"

export STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-1800}"

# Ascend 运行环境；set_env.sh 内部引用未定义变量，source 期间临时关闭 -u。
set +u
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
set -u
export ASCEND_RT_VISIBLE_DEVICES="$NPU_DEVICES"

# 容器内非交互 shell 的 PATH 可能不含正确的 python（缺 numpy 的系统 python 优先）；
# 若存在带完整依赖的解释器则优先使用。路径因环境而异。
if [[ -x /usr/local/python3.12.15/bin/python3 ]]; then
  export PATH="/usr/local/python3.12.15/bin:$PATH"
fi

export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"           # 需修改：单机多卡一般 lo 可用，多机改实际网卡
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-lo}"           # 需修改：同上
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"

if [[ -n "$SGLANG_ROOT" ]]; then
  export PYTHONPATH="$SGLANG_ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
fi
