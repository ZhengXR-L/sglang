"""Manually run the Qwen3 GSM8K regression for load-scaled shortest prefill."""

import os
import unittest

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.test_utils import CustomTestCase

BASE_ARGS = [
    "--device",
    "npu",
    "--attention-backend",
    "ascend",
    "--tp-size",
    "1",
    "--dtype",
    "bfloat16",
    "--schedule-policy",
    "shortest-prefill-first",
    "--chunked-prefill-size",
    "1024",
    "--page-size",
    "128",
    "--random-seed",
    "0",
    "--disable-overlap-schedule",
    "--disable-decode-cuda-graph",
    "--skip-server-warmup",
]
FEATURE_ARGS = [
    "--shortest-prefill-boundary-halving-chunks",
    "1",
    "--shortest-prefill-boundary-decay-start-chunks",
    "2",
    "--shortest-prefill-budget-min-ratio",
    "0.125",
    "--shortest-prefill-budget-doubling-chunks",
    "1",
]
TEST_ENVS = {"PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True"}


@unittest.skipUnless(
    os.environ.get("GSM8K_MODEL_PATH") and os.environ.get("GSM8K_ACCURACY"),
    "Set GSM8K_MODEL_PATH and GSM8K_ACCURACY to run this manual regression",
)
class TestQwen3ShortestPrefillGSM8K(GSM8KAscendMixin, CustomTestCase):
    model = os.environ.get("GSM8K_MODEL_PATH", "/path/to/Qwen3-8B")
    other_args = BASE_ARGS + FEATURE_ARGS
    env = {**os.environ, **TEST_ENVS}
    num_questions = int(os.environ.get("GSM8K_NUM_QUESTIONS", "200"))
    gsm8k_num_shots = int(os.environ.get("GSM8K_NUM_SHOTS", "5"))
    gsm8k_data_path = os.environ.get("GSM8K_DATA_PATH")
    timeout_for_server_launch = 300

    @classmethod
    def setUpClass(cls):
        cls.accuracy = float(os.environ["GSM8K_ACCURACY"])
        if not 0 <= cls.accuracy <= 1:
            raise ValueError("GSM8K_ACCURACY must be between 0 and 1")
        super().setUpClass()


if __name__ == "__main__":
    unittest.main()
