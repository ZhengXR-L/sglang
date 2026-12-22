"""NPU e2e tests for --enable-watermark, --watermark-algorithm, and --watermark-config."""

import json
import os
import tempfile
import unittest

import requests

from sglang.srt.sampling.watermarking import WatermarkDetector
from sglang.srt.sampling.watermarking.synthid.algorithm import SynthIDConfig
from sglang.test.ascend.test_ascend_utils import LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.synthid_utils import (
    SYNTHID_TEST_KEYS,
    synthid_g_values,
    synthid_z_score,
)
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_npu_ci(est_time=500, suite="full-test-1-npu-a3", nightly=True)

_MODEL = LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH
_PROMPT = (
    "Write a long, varied field guide to urban trees. Include many species, "
    "observations, and practical examples."
)
_SERVER_ARGS = [
    "--attention-backend",
    "ascend",
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
]

_KEY_A = "0123456789abcdef"
_KEY_B = "fedcba9876543210"
_GUMBEL_CONTEXT_WINDOW = 3
_GUMBEL_CONFIG = {
    "key": _KEY_A,
    "context_window": _GUMBEL_CONTEXT_WINDOW,
    "default_enabled": True,
}

_SYNTHID_CONFIG = SynthIDConfig(
    keys=SYNTHID_TEST_KEYS,
    ngram_len=3,
    num_candidates=128,
    context_history_size=64,
)
_SYNTHID_CONFIG_JSON = json.dumps(
    {
        "keys": list(SYNTHID_TEST_KEYS),
        "ngram_len": 3,
        "num_candidates": 128,
        "context_history_size": 64,
        "default_enabled": True,
    }
)


def _chat_payload(watermark=None, *, max_tokens):
    payload = {
        "model": _MODEL,
        "messages": [{"role": "user", "content": _PROMPT}],
        "temperature": 1.0,
        "top_p": 0.95,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "return_token_ids": True,
    }
    if watermark is not None:
        payload["watermark"] = watermark
    return payload


def _gumbel_statistics(choice, key):
    return (
        WatermarkDetector(key, context_window=_GUMBEL_CONTEXT_WINDOW)
        .detect_tokens(
            choice["response_token_ids"],
            prompt_token_ids=choice["prompt_token_ids"],
        )
        .combined
    )


def _synthid_z_score(output_ids):
    return synthid_z_score(
        synthid_g_values(output_ids, _SYNTHID_CONFIG), len(_SYNTHID_CONFIG.keys)
    )


class TestNpuGumbelWatermark(CustomTestCase):
    process = None
    config_path = None

    @classmethod
    def setUpClass(cls):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as config_file:
            json.dump(_GUMBEL_CONFIG, config_file)
            cls.config_path = config_file.name
        os.chmod(cls.config_path, 0o600)
        cls.process = popen_launch_server(
            _MODEL,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                *_SERVER_ARGS,
                "--enable-watermark",
                "--watermark-algorithm",
                "gumbel",
                "--watermark-config",
                cls.config_path,
            ],
        )

    @classmethod
    def tearDownClass(cls):
        if cls.process is not None:
            terminate_and_kill_process_tree(cls.process)
        if cls.config_path is not None and os.path.exists(cls.config_path):
            os.unlink(cls.config_path)

    def _assert_detected(self, response, key, *, other_key=None):
        self.assertEqual(response.status_code, 200, response.text)
        choice = response.json()["choices"][0]
        statistics = _gumbel_statistics(choice, key)
        self.assertGreaterEqual(statistics.num_contexts, 100)
        self.assertGreaterEqual(statistics.z_score, 5.0)
        if other_key is not None:
            other = _gumbel_statistics(choice, other_key)
            self.assertGreaterEqual(statistics.z_score - other.z_score, 4.0)

    def test_default_enabled_uses_server_key(self):
        response = requests.post(
            f"{DEFAULT_URL_FOR_TEST}/v1/chat/completions",
            json=_chat_payload(max_tokens=512),
            timeout=300,
        )
        self._assert_detected(response, _KEY_A, other_key=_KEY_B)

    def test_request_key_override_is_detectable(self):
        response = requests.post(
            f"{DEFAULT_URL_FOR_TEST}/v1/chat/completions",
            json=_chat_payload({"key": _KEY_B}, max_tokens=512),
            timeout=300,
        )
        self._assert_detected(response, _KEY_B, other_key=_KEY_A)


class TestNpuSynthIDWatermark(CustomTestCase):
    process = None

    @classmethod
    def setUpClass(cls):
        cls.process = popen_launch_server(
            _MODEL,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                *_SERVER_ARGS,
                "--enable-watermark",
                "--watermark-algorithm",
                "synthid",
                "--watermark-config",
                _SYNTHID_CONFIG_JSON,
            ],
        )

    @classmethod
    def tearDownClass(cls):
        if cls.process is not None:
            terminate_and_kill_process_tree(cls.process)

    def test_default_enabled_is_detectable(self):
        response = requests.post(
            f"{DEFAULT_URL_FOR_TEST}/v1/chat/completions",
            json=_chat_payload(max_tokens=256),
            timeout=300,
        )
        self.assertEqual(response.status_code, 200, response.text)
        output_ids = response.json()["choices"][0]["response_token_ids"]
        self.assertGreater(_synthid_z_score(output_ids), 4.0)

    def test_per_request_opt_out_is_not_watermarked(self):
        response = requests.post(
            f"{DEFAULT_URL_FOR_TEST}/v1/chat/completions",
            json=_chat_payload({"enabled": False}, max_tokens=128),
            timeout=300,
        )
        self.assertEqual(response.status_code, 200, response.text)
        output_ids = response.json()["choices"][0]["response_token_ids"]
        self.assertLess(abs(_synthid_z_score(output_ids)), 4.0)


if __name__ == "__main__":
    unittest.main()
