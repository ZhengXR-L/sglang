#!/usr/bin/env bash
# 容器内运行 GSM8K 精度用例的包装：source CANN、修正 python、注入仓库 PYTHONPATH
set -euo pipefail
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
export PATH="/usr/local/python3.12.15/bin:$PATH"
export PYTHONPATH="/home/lzx/workspace/sglang/python${PYTHONPATH:+:$PYTHONPATH}"
cd /home/lzx/workspace/sglang
exec /usr/local/python3.12.15/bin/python3 -m unittest -v \
  sglang.test.ascend.e2e.test_qwen3_8b_gsm8k_prefill_delayer_coalesce
