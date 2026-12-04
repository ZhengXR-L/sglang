"""Compare GLM-5.2-W4A8C8 GSM8K accuracy before and after pure L2 hits.

From the repository root on an Ascend host:

    GSM8K_MODEL_PATH=/path/to/GLM-5.2-w4a8c8 \
      ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
      python test/manual/hicache/test_glm52_w4a8c8_gsm8k_l2.py -v

The default uses 200 test questions and five examples from the training split.
Set GSM8K_NUM_QUESTIONS=1319 for the full test set and raise GSM8K_HICACHE_RATIO
to fit it. Local train/test JSONL files can be supplied through
GSM8K_TRAIN_PATH and GSM8K_TEST_PATH. Use GSM8K_OUTPUT_DIR to select the
directory for the per-request JSONL and the final JSON summary. Set
GSM8K_ACCURACY only if a measured absolute accuracy floor is available.
"""

import json
import math
import os
import random
import subprocess
import tempfile
import unittest
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import requests
from transformers import AutoTokenizer

from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import is_npu
from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.simple_eval_mixed_prefix_gsm8k import (
    GSM8K_URL,
    INVALID,
    get_answer_value,
    get_few_shot_examples,
    get_one_example,
)
from sglang.utils import download_and_cache_file, read_jsonl

PAGE_SIZE = 128
MAX_TOTAL_TOKENS = int(os.environ.get("GSM8K_MAX_TOTAL_TOKENS", "4096"))
HICACHE_RATIO = float(os.environ.get("GSM8K_HICACHE_RATIO", "160"))
MAX_NEW_TOKENS = int(os.environ.get("GSM8K_MAX_NEW_TOKENS", "512"))
PARALLEL = int(os.environ.get("GSM8K_PARALLEL", "4"))
REQUEST_TIMEOUT = int(os.environ.get("GSM8K_REQUEST_TIMEOUT", "600"))
TP_SIZE = os.environ.get("GSM8K_TP_SIZE") or str(
    len(os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(","))
)

BASE_ARGS = [
    "--trust-remote-code",
    "--attention-backend", "ascend",
    "--quantization", "modelslim",
    "--tp-size", TP_SIZE,
    "--mem-fraction-static", os.environ.get("GSM8K_MEM_FRACTION_STATIC", "0.89"),
    "--max-total-tokens", str(MAX_TOTAL_TOKENS),
    "--max-running-requests", str(PARALLEL),
    "--page-size", str(PAGE_SIZE),
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
]
FEATURE_ARGS = [
    "--speculative-algorithm", "NEXTN",
    "--speculative-num-steps", "3",
    "--speculative-eagle-topk", "1",
    "--speculative-num-draft-tokens", "4",
    "--enable-hierarchical-cache",
    "--hicache-io-backend", "kernel_ascend",
    "--hicache-mem-layout", "page_first_kv_split",
    "--hicache-write-policy", "write_through",
    "--hicache-ratio", str(HICACHE_RATIO),
    "--radix-eviction-policy", "lru",
]
TEST_ENVS = {
    "HCCL_OP_EXPANSION_MODE": os.environ.get("HCCL_OP_EXPANSION_MODE", "AIV"),
    "SGLANG_HICACHE_HOST_MEM_BACKEND": os.environ.get(
        "SGLANG_HICACHE_HOST_MEM_BACKEND", "acl"
    ),
}


@unittest.skipUnless(is_npu(), "Ascend NPU required")
class TestGlm52W4A8C8Gsm8kL2(GSM8KAscendMixin, unittest.TestCase):
    model = os.environ.get("GSM8K_MODEL_PATH", "/path/to/GLM-5.2-w4a8c8")
    other_args = BASE_ARGS + FEATURE_ARGS
    env = {**os.environ, **TEST_ENVS}
    num_questions = int(os.environ.get("GSM8K_NUM_QUESTIONS", "200"))
    gsm8k_num_shots = int(os.environ.get("GSM8K_NUM_SHOTS", "5"))
    timeout_for_server_launch = int(os.environ.get("GSM8K_STARTUP_TIMEOUT", "1800"))

    def _generate(self, payload):
        response = requests.post(
            f"{self.base_url}/generate", json=payload, timeout=REQUEST_TIMEOUT
        )
        response.raise_for_status()
        return response.json()

    def test_gsm8k(self):
        output_dir = Path(
            os.environ.get("GSM8K_OUTPUT_DIR") or tempfile.mkdtemp(prefix="gsm8k-l2-")
        ).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        result_path = output_dir / "result.json"
        result_path.unlink(missing_ok=True)
        print(f"GSM8K L2 results: {output_dir}", flush=True)

        response = requests.get(f"{self.base_url}/server_info", timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        info = response.json()
        page_size = info["page_size"]
        spec = SpeculativeAlgorithm.from_string(info["speculative_algorithm"])
        self.assertTrue(spec.is_eagle(), "Expected GLM NEXTN/EAGLE speculation")
        device_tokens = info["max_total_num_tokens"]
        max_input_tokens = info["max_req_input_len"]

        train_path = os.environ.get("GSM8K_TRAIN_PATH") or download_and_cache_file(
            GSM8K_URL.replace("/test.jsonl", "/train.jsonl")
        )
        test_path = os.environ.get("GSM8K_TEST_PATH") or download_and_cache_file(
            GSM8K_URL
        )
        train = list(read_jsonl(train_path))
        questions = list(read_jsonl(test_path))[: self.num_questions]
        self.assertEqual(len(questions), self.num_questions)
        self.assertTrue(questions, "Select at least one GSM8K question")
        prefix = get_few_shot_examples(train, self.gsm8k_num_shots)
        tokenizer = AutoTokenizer.from_pretrained(self.model, trust_remote_code=True)
        run_id = uuid4().hex
        payloads, expected_hits, answers = [], [], []
        for i, question in enumerate(questions):
            ids = tokenizer.encode(
                prefix + get_one_example([question], 0, include_answer=False),
                add_special_tokens=False,
            )
            # NEXTN uses bigram keys and excludes the final prompt token.
            key = RadixKey(array("q", ids), is_bigram=True, limit=len(ids) - 1)
            expected_hit = len(key.page_aligned(page_size))
            self.assertGreater(
                expected_hit, 0, f"Question {i + 1} has no cacheable page"
            )
            self.assertLessEqual(len(ids), max_input_tokens)
            payloads.append(
                {
                    "input_ids": ids,
                    "cache_salt": f"{run_id}:question:{i}",
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": MAX_NEW_TOKENS,
                        "stop": ["Question", "Assistant:", "<|separator|>"],
                    },
                }
            )
            expected_hits.append(expected_hit)
            answers.append(get_answer_value(question["answer"]))
        self.assertNotIn(INVALID, answers, "GSM8K ground truth could not be parsed")

        # Back-to-back unique fillers cover more pages than the entire L1 pool.
        filler_length = min(device_tokens - 2 * page_size, max_input_tokens - 1)
        filler_pages = (filler_length - 1) // page_size
        self.assertGreater(filler_pages, 0, "Device pool is too small for eviction")
        filler_count = device_tokens // (filler_pages * page_size) + 1
        # Budget prompt pages, both rounds' possible generated tails, and fillers.
        required_host_tokens = sum(
            (math.ceil(len(payload["input_ids"]) / page_size) + 1) * page_size
            + 2 * math.ceil(MAX_NEW_TOKENS / page_size) * page_size
            for payload in payloads
        ) + filler_count * math.ceil((filler_length + 1) / page_size) * page_size
        self.assertGreaterEqual(
            int(device_tokens * HICACHE_RATIO),
            required_host_tokens,
            "Increase GSM8K_HICACHE_RATIO to at least "
            f"{math.ceil(required_host_tokens / device_tokens)} for this run",
        )

        def run_round(phase, executor, log):
            rows = []
            for i, response in enumerate(executor.map(self._generate, payloads)):
                meta = response["meta_info"]
                hit = meta.get("cached_tokens_details") or {}
                prediction = get_answer_value(response["text"])
                row = {
                    "question": i + 1,
                    "phase": phase,
                    "expected_host_tokens": expected_hits[i] if phase == "l2" else 0,
                    "cached_tokens": meta.get("cached_tokens", 0),
                    "host": hit.get("host", 0),
                    "device": hit.get("device", 0),
                    "storage": hit.get("storage", 0),
                    "target": answers[i],
                    "prediction": prediction,
                    "correct": prediction == answers[i],
                    "spec_accept_rate": meta.get("spec_accept_rate"),
                    "generated_text": response["text"],
                }
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
            return rows

        with (
            ThreadPoolExecutor(max_workers=PARALLEL) as executor,
            (output_dir / "requests.jsonl").open("w", encoding="utf-8") as log,
        ):
            cold = run_round("cold", executor, log)
            rng = random.Random(52)
            vocabulary = sorted({token for p in payloads for token in p["input_ids"]})
            for i in range(filler_count):
                self._generate(
                    {
                        "input_ids": rng.choices(vocabulary, k=filler_length),
                        "cache_salt": f"{run_id}:filler:{i}",
                        "sampling_params": {"temperature": 0, "max_new_tokens": 1},
                    }
                )
            warm = run_round("l2", executor, log)

        cold_hits = [row["question"] for row in cold if row["cached_tokens"]]
        bad_hits = [
            row["question"]
            for row in warm
            if (
                row["host"] != row["expected_host_tokens"]
                or row["cached_tokens"] != row["host"]
                or row["device"]
                or row["storage"]
            )
        ]
        missing_spec = [
            (row["phase"], row["question"])
            for row in cold + warm
            if row["spec_accept_rate"] is None
        ]
        cold_correct = sum(row["correct"] for row in cold)
        l2_correct = sum(row["correct"] for row in warm)
        result = {
            "model": self.model,
            "sglang_commit": subprocess.getoutput("git rev-parse --short HEAD"),
            "server_command": self.server_cmd,
            "questions": len(questions),
            "num_shots": self.gsm8k_num_shots,
            "eviction_requests": filler_count,
            "eviction_prompt_tokens": filler_length,
            "cold_correct": cold_correct,
            "l2_correct": l2_correct,
            "cold_accuracy": cold_correct / len(questions),
            "l2_accuracy": l2_correct / len(questions),
            "pure_host_hit_requests": len(warm) - len(bad_hits),
            "cold_hit_questions": cold_hits,
            "non_full_host_hit_questions": bad_hits,
            "missing_spec_accept_rate": missing_spec,
            "correctness_changed_questions": [
                a["question"] for a, b in zip(cold, warm) if a["correct"] != b["correct"]
            ],
        }
        summary = json.dumps(result, ensure_ascii=False, indent=2)
        result_path.write_text(summary + "\n", encoding="utf-8")
        print(summary, flush=True)
        self.assertFalse(cold_hits, "Round 1 must be cold")
        self.assertFalse(bad_hits, "Round 2 must fully hit L2 for every cacheable prefix")
        self.assertFalse(missing_spec, "Expected speculation metrics on both rounds")
        self.assertEqual(
            cold_correct, l2_correct, "GSM8K accuracy changed after L2 reload"
        )
        if (floor := os.environ.get("GSM8K_ACCURACY")) is not None:
            self.assertGreaterEqual(result["l2_accuracy"], float(floor))


if __name__ == "__main__":
    unittest.main()
