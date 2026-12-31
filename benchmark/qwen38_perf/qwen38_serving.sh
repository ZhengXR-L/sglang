echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
sysctl -w kernel.sched_migration_cost_ns=50000
# bind cpu
export SGLANG_SET_CPU_AFFINITY=1
unset https_proxy
unset http_proxy
unset HTTPS_PROXY
unset HTTP_PROXY
unset ASCEND_LAUNCH_BLOCKING

source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/bin/set_env.bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

NPU_DEVICES=2
export ASCEND_RT_VISIBLE_DEVICES="$NPU_DEVICES"
# export ASCEND_USE_FIA=1

export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True,pin_memory_expandable_segments:True}"
export PYTHONPATH=/home/lzx/workspace/sglang/python:$PYTHONPATH


MODEL_PATH=/mnt/paas/weights/Qwen3.8-27B-w8a8-newest
mkdir -p /home/l00889655/run_file/qwen3.8-27B/log

# performance
# export SGLANG_TORCH_PROFILER_DIR="./sglang_profile/aiv/"
# export SGLANG_PROFILE_WITH_STACK=False

sglang serve \
    --model-path "$MODEL_PATH" \
    --host 127.0.0.1 --port 32420 --trust-remote-code \
    --device npu --attention-backend ascend \
    --tp-size 2 --mem-fraction-static 0.8 \
    --max-total-tokens 81920 --page-size 128 \
    --chunked-prefill-size 4096 --max-prefill-tokens 16384 \
    --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode full \
    --dtype bfloat16 --mamba-ssm-dtype bfloat16 \
    --hybrid-cache-checkpoints-level 2 \
    --max-running-requests 48 \
    --incremental-streaming-output --watchdog-timeout 900 \
    --cuda-graph-bs-decode 1 2 4 8 12 16 24 32 48 \
    --speculative-algorithm NEXTN --speculative-num-steps 3 \
    --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
    2>&1 | tee /home/l00889655/run_file/qwen3.8-27B/log/server.log

    # --admin-api-key "123" \