"""Watermark PyTorch fallback tests for non-CUDA devices such as Ascend NPU.

These run on CPU without an accelerator card; real NPU execution is covered by
test/registered/npu/basic_function/sampling/test_npu_watermark.py.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.watermarking.config import parse_watermark_key
from sglang.srt.sampling.watermarking.gumbel.state import WatermarkState
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_DEVICE = "cpu"
_KEY = parse_watermark_key("0123456789abcdef")


def _sampling_info(device, top_ks):
    return SimpleNamespace(
        temperatures=torch.ones((len(top_ks), 1), device=device),
        top_ks=torch.tensor(top_ks, dtype=torch.int32, device=device),
        top_ps=torch.ones(len(top_ks), device=device),
        min_ps=torch.zeros(len(top_ks), device=device),
        facts=SamplingFacts(max_top_k=max(top_ks)),
    )


def _watermark_rows(device, num_rows, context_window):
    return (
        torch.full((num_rows,), _KEY, dtype=torch.int64, device=device),
        torch.full((num_rows,), context_window, dtype=torch.int32, device=device),
    )


class TestGumbelTorchFallback(CustomTestCase):
    def test_force_and_append_use_torch_fallback(self):
        state = WatermarkState(
            max_num_reqs=2,
            context_window=2,
            max_contexts_per_req=8,
            vocab_size=64,
            device=_DEVICE,
        )
        self.assertEqual(state.partial_scores_buffer.numel(), 0)

        req_pool_indices = torch.tensor([0, 1], dtype=torch.int64, device=_DEVICE)
        state.init_from_prompt(req_pool_indices, [[10, 11], [20, 21]])
        keys, context_windows = _watermark_rows(_DEVICE, 2, 2)
        logits = torch.zeros((2, 64), device=_DEVICE)
        state.force(
            logits,
            req_pool_indices,
            _sampling_info(_DEVICE, [64, 1]),
            keys,
            context_windows,
            torch.tensor([True, False], dtype=torch.bool, device=_DEVICE),
        )
        self.assertEqual(int(torch.isfinite(logits[0]).sum()), 1)
        self.assertTrue(torch.equal(logits[1], torch.zeros(64, device=_DEVICE)))
        self.assertEqual(state.num_watermarked_contexts.tolist(), [1, 0])

        state.append(
            req_pool_indices[:1], torch.tensor([12], dtype=torch.int32, device=_DEVICE)
        )
        contexts, lengths = state.contexts_tail(
            req_pool_indices[:1], context_windows[:1]
        )
        self.assertEqual(lengths.tolist(), [2])
        self.assertEqual(contexts[0].tolist(), [11, 12])

    def test_speculative_paths_use_torch_fallback(self):
        draft_token_num = 4
        vocab_size = 257
        req_pool_indices = torch.tensor([1], dtype=torch.int32, device=_DEVICE)
        state = WatermarkState(
            max_num_reqs=4,
            context_window=4,
            max_contexts_per_req=16,
            vocab_size=vocab_size,
            device=_DEVICE,
        )
        state.init_from_prompt(req_pool_indices, [[10, 11, 12, 13]])

        draft_tokens = torch.tensor([30, 31, 31, 33], dtype=torch.int32, device=_DEVICE)
        positions = torch.tensor([6, 7, 7, 8], dtype=torch.int64, device=_DEVICE)
        tree_rows = (
            (True, False, False, False),
            (True, True, False, False),
            (True, False, True, False),
            (True, True, False, True),
        )
        custom_mask = torch.tensor(
            [value for row in tree_rows for value in (True,) * 6 + row],
            dtype=torch.bool,
            device=_DEVICE,
        )
        keys, context_windows = _watermark_rows(_DEVICE, 1, 4)
        logits = torch.zeros((draft_token_num, vocab_size), device=_DEVICE)

        contexts, context_lengths = state.speculative_contexts(
            req_pool_indices=req_pool_indices,
            draft_tokens=draft_tokens,
            custom_mask=custom_mask,
            positions=positions,
            draft_token_num=draft_token_num,
            full_mask=True,
            context_windows=context_windows,
        )
        hashes, selected = state.force_speculative(
            logits=logits,
            req_pool_indices=req_pool_indices,
            contexts=contexts,
            context_lengths=context_lengths,
            sampling_info=_sampling_info(_DEVICE, [64]),
            draft_token_num=draft_token_num,
            keys=keys,
            watermark_enabled=torch.tensor([True], dtype=torch.bool, device=_DEVICE),
        )
        # Rows 1 and 2 share a context, so repeated-context admission leaves row 2 alone.
        self.assertEqual(selected.tolist(), [True, True, False, True])
        self.assertEqual(hashes[1].item(), hashes[2].item())
        self.assertEqual(
            torch.isfinite(logits).sum(dim=1).tolist(), [1, 1, vocab_size, 1]
        )

        # Accepted path 0 -> 1 -> 3 commits three contexts and the sampled tokens.
        accept_lens = torch.tensor([3], dtype=torch.int32, device=_DEVICE)
        state.record_speculative(
            req_pool_indices,
            hashes,
            selected,
            torch.tensor([[0, 1, 3, -1]], dtype=torch.int64, device=_DEVICE),
            accept_lens,
        )
        state.append_speculative(
            req_pool_indices,
            torch.tensor([[14, 15, 16, 0]], dtype=torch.int32, device=_DEVICE),
            accept_lens,
        )
        self.assertEqual(state.num_watermarked_contexts.tolist(), [0, 3, 0, 0])
        self.assertEqual(
            state.watermarked_context_hashes[1, :3].tolist(),
            hashes[selected].to(torch.int32).tolist(),
        )
        contexts, lengths = state.contexts_tail(req_pool_indices)
        self.assertEqual(contexts.tolist(), [[13, 14, 15, 16]])
        self.assertEqual(lengths.tolist(), [4])


if __name__ == "__main__":
    unittest.main()
