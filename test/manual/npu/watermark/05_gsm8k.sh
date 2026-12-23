#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ $# == 1 ]] || { echo 'bash 05_gsm8k.sh <output_dir>'; exit 2; }
mkdir -p "$1"
out=$(cd -- "$1" && pwd)
[[ -z $(ls -A "$out") ]] || { echo "请使用空目录 $out"; exit 2; }
trap 'echo "输出目录 $out"; printf "%s\n" "$out"/*.log' EXIT
source "$HERE/env.sh" >"$out/env.log" 2>&1
: "${GSM8K_ACCURACY:?请提供同配置历史精度门槛}"
if [[ ${GITHUB_WORKFLOW_REF:-} == *pr-test-npu.yml* ]]; then
    echo '该流水线只运行 smoke，无法执行 GSM8K 精度验证'
    exit 2
fi
if [[ -z $GSM8K_CONFIG ]]; then
    python3 "$HERE/run_case.py" "$out" prepare >"$out/plan.log" 2>&1
    export GSM8K_CONFIG="$out/$GSM8K_ALGORITHM.json"
fi
[[ -s $GSM8K_CONFIG ]] || { echo "找不到 GSM8K_CONFIG 配置"; exit 2; }
{
    printf '源码 %s @ %s\n模型 %s，使用原权重，Ascend TP1，卡 %s\n' \
        "$SGLANG_ROOT" "$CODE_REVISION" "$GSM8K_MODEL_PATH" "$ASCEND_RT_VISIBLE_DEVICES"
    printf '算法 %s，配置 %s，题数 %s，示例数 %s，阈值 %s\n' \
        "$GSM8K_ALGORITHM" "$GSM8K_CONFIG" "$GSM8K_NUM_QUESTIONS" "$GSM8K_NUM_SHOTS" "$GSM8K_ACCURACY"
    echo 'python3 -m unittest -v sglang.test.ascend.e2e.test_qwen3_8b_gsm8k_watermark'
    python3 -m unittest -v sglang.test.ascend.e2e.test_qwen3_8b_gsm8k_watermark
} >"$out/unittest.log" 2>&1
