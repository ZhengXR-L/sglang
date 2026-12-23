"""Qwen3-8B 水印服务的 GSM8K 精度回归，阈值由相同配置的历史实测提供。"""

import os
import unittest
from typing import ClassVar

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=1800, suite="full-test-1-npu-a3", nightly=True)

if not os.environ.get("GSM8K_ACCURACY") or not os.environ.get("GSM8K_CONFIG"):
    raise unittest.SkipTest("水印精度用例需要 GSM8K_ACCURACY 与 GSM8K_CONFIG")

MODEL = os.environ.get("GSM8K_MODEL_PATH", "/path/to/model")
ACCURACY = float(os.environ["GSM8K_ACCURACY"])
NUM_QUESTIONS = int(os.environ.get("GSM8K_NUM_QUESTIONS", "200"))
NUM_SHOTS = int(os.environ.get("GSM8K_NUM_SHOTS", "8"))
if not 0 < ACCURACY <= 1 or NUM_QUESTIONS <= 0 or NUM_SHOTS < 0:
    raise ValueError("请核对精度门槛、题数与示例数")
if NUM_QUESTIONS + NUM_SHOTS > 1319:
    raise ValueError("当前评测器从测试集取示例，评测全部 1319 题请使用 0-shot")

TEST_ENVS = {"HCCL_BUFFSIZE": os.environ.get("HCCL_BUFFSIZE", "768")}
BASE_ARGS = [
    "--device",
    "npu",
    "--attention-backend",
    "ascend",
    "--sampling-backend",
    "pytorch",
    "--mem-fraction-static",
    os.environ.get("MEM_FRACTION", "0.52"),
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
    "--max-running-requests",
    os.environ.get("BATCH_SIZE", "8"),
    "--context-length",
    "4096",
    "--random-seed",
    os.environ.get("SEED", "1234"),
]
FEATURE_ARGS = [
    "--enable-watermark",
    "--watermark-algorithm",
    os.environ.get("GSM8K_ALGORITHM", "gumbel"),
    "--watermark-config",
    os.environ["GSM8K_CONFIG"],
]


class TestQwen3WatermarkGSM8K(GSM8KAscendMixin, CustomTestCase):
    model = MODEL
    other_args = BASE_ARGS + FEATURE_ARGS
    env: ClassVar[dict] = {**os.environ, **TEST_ENVS}
    accuracy = ACCURACY
    num_questions = NUM_QUESTIONS
    gsm8k_num_shots = NUM_SHOTS
    timeout_for_server_launch = int(os.environ.get("STARTUP_TIMEOUT", "1800"))


if __name__ == "__main__":
    unittest.main()
