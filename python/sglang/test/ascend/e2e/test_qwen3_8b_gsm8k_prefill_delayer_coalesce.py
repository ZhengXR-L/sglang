"""GSM8K accuracy regression: Qwen3-8B on NPU with prefill-delayer coalesce enabled.

开启 prefill delayer coalesce 模式及全部调参参数（默认生产取值），
断言 GSM8K 抽样精度不低于阈值。阈值必填，取同配置实测精度略低值；
对比基线时把 FEATURE_ARGS 置空后用同一文件重跑。

实测记录（200 题 / 5-shot / 提交 6cab390896）：
  - 910B（卡 14,15 / tp2+attn_dp2 / FIA 无需）：accuracy = 0.965, throughput = 521.7 token/s
  - 950DT（卡 0,1 / tp2+attn_dp1 / ASCEND_USE_FIA=1 / 关 decode graph / 并发 4）：
    accuracy = 0.960
    注意：950DT 上 FIA 在深并发（≥32）下存在 HCCL 集合通信挂死（EI0006），
    精度验证需 GSM8K_PARALLEL=4 + GSM8K_ATTN_DP_SIZE=1；graph 捕获与 DP attention
    组合存在死锁，需 --disable-decode-cuda-graph
"""

import os
import unittest

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

# 2-chip NPU 精度档位；本地复现时该注册仅为 CI 标记（运行时 no-op）。
register_npu_ci(est_time=1500, suite="extra-c-acc-test-2-npu-a3")

MODEL = os.environ.get("GSM8K_MODEL_PATH", "/mnt/paas/weights/Qwen3-8B")  # 需按环境替换
NUM_QUESTIONS = int(os.environ.get("GSM8K_NUM_QUESTIONS", "200"))
NUM_SHOTS = int(os.environ.get("GSM8K_NUM_SHOTS", "5"))
ACCURACY = float(os.environ["GSM8K_ACCURACY"])  # 必填：同配置实测精度略低的值
# DP attention 宽度：950DT 上 FIA + DP attention 持续并发存在集合通信死锁时，
# 用 GSM8K_ATTN_DP_SIZE=1 回退普通 TP（coalesce 参数仍生效，仅无跨 rank 对齐）
ATTN_DP_SIZE = int(os.environ.get("GSM8K_ATTN_DP_SIZE", "2"))

TEST_ENVS = {
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "HCCL_SOCKET_IFNAME": "lo",
    "GLOO_SOCKET_IFNAME": "lo",
    # 与本机型已知良好配置（test/registered/npu/accuracy/qwen3-8b/）对齐：
    # AIV 影响 HCCL 算子展开，缺失时 950DT(arch35) 上 FIA 集合通信会挂死
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
}
# 注意：不继承 GSM8KAscendMixin.env 里为 910B 调优的 HCCL/自定义 allreduce 变量
# （USE_VLLM_CUSTOM_ALLREDUCE/P2P_HCCL_BUFFSIZE/HCCL_EXEC_TIMEOUT 等），
# 它们在 950DT(arch35) 上会导致 HCCL 集合通信挂死；服务环境与功能验证保持一致。

# 部署形态：与功能验证一致（2 die，TP2 + DP attention 2，chunked prefill 16k）
# --disable-decode-cuda-graph：950DT 上 decode graph 捕获与 DP attention 集合通信死锁的规避
# （910B 无需此 flag；graph 开关不影响数值精度）
BASE_ARGS = [
    "--trust-remote-code",
    "--device",
    "npu",
    "--attention-backend",
    "ascend",
    "--tp-size",
    "2",
    "--attn-dp-size",
    ATTN_DP_SIZE,
    "--chunked-prefill-size",
    "16384",
    "--max-running-requests",
    "32",
    "--mem-fraction-static",
    "0.85",
    "--disable-decode-cuda-graph",
    "--random-seed",
    "0",
    "--disable-radix-cache",
]

# 被测特性：coalesce 模式及全部调参参数，单独成表便于去掉后重跑对照
FEATURE_ARGS = [
    "--enable-prefill-delayer",
    "--prefill-delayer-mode",
    "coalesce",
    "--prefill-delayer-fill-ratio",
    "0.9",
    "--prefill-delayer-stall-ticks",
    "10",
    "--prefill-delayer-ttft-ticks",
    "200",
    "--prefill-delayer-kv-high-watermark",
    "0.9",
]


class TestQwen3_8bGsm8kPrefillDelayerCoalesce(GSM8KAscendMixin, CustomTestCase):
    """开启 coalesce 全参数，断言 GSM8K 抽样精度不低于阈值。"""

    model = MODEL
    other_args = BASE_ARGS + FEATURE_ARGS
    env = {**os.environ, **TEST_ENVS}
    accuracy = ACCURACY
    num_questions = NUM_QUESTIONS
    gsm8k_num_shots = NUM_SHOTS
    # 并发线程数：950DT 上 FIA 在深并发下存在集合通信竞态，可用 GSM8K_PARALLEL 降载验证
    gsm8k_parallel = int(os.environ.get("GSM8K_PARALLEL", "128"))
    timeout_for_server_launch = 1800


if __name__ == "__main__":
    unittest.main()
