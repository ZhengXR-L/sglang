"""Transfer packed MTP draft indexer pages through HiCache L2 on Ascend."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.device_pool_info import MLABufferInfo, MLASplitBuffers
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-b-test-1-npu-a3")

PAGE_SIZE = 128
DEVICE_PAGES = 4
HOST_PAGES = 5
SRC_PAGE, HOST_PAGE, DST_PAGE = 1, 2, 3


def make_buffer_info(device, index_page_size, packed_fp8):
    dtype = torch.uint8 if packed_fp8 else torch.bfloat16
    k_width = 656 if packed_fp8 else 512
    v_width = 0 if packed_fp8 else 64
    buffers = MLASplitBuffers(
        k=torch.zeros(
            (1, DEVICE_PAGES, PAGE_SIZE, 1, k_width), dtype=dtype, device=device
        ),
        v=torch.zeros(
            (1, DEVICE_PAGES, PAGE_SIZE, 1, v_width), dtype=dtype, device=device
        ),
        index_k=torch.zeros(
            (1, DEVICE_PAGES, index_page_size, 1, 128), dtype=dtype, device=device
        ),
        index_scales=(
            torch.zeros(
                (1, DEVICE_PAGES, index_page_size, 1),
                dtype=torch.float32,
                device=device,
            )
            if packed_fp8
            else None
        ),
        index_layer_indices=(0,),
        k_width=k_width,
        v_width=v_width,
        index_width=128,
    )
    return MLABufferInfo(
        buffers=buffers,
        native_buffers=lambda: buffers,
        data_ptrs=None,
        layer_indices=(0,),
        device_layer_num=1,
        page_size=PAGE_SIZE,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        kv_cache_dim=k_width + v_width,
        dtype=dtype,
        device=device,
        packed_fp8=packed_fp8,
    )


@unittest.skipUnless(is_npu(), "Ascend NPU required")
class TestNpuHiCacheMlaDraftIndexer(unittest.TestCase):
    @patch.dict("os.environ", {"SGLANG_HICACHE_HOST_MEM_BACKEND": "acl"})
    def test_draft_indexer_l2_round_trip(self):
        for layout in ("page_first_kv_split", "layer_first_kv_split"):
            for index_page_size, packed_fp8 in (
                (PAGE_SIZE, False),
                (PAGE_SIZE // 4, False),
                (PAGE_SIZE, True),
            ):
                with self.subTest(
                    layout=layout, index_page_size=index_page_size, packed_fp8=packed_fp8
                ):
                    self._check_round_trip(layout, index_page_size, packed_fp8)

    def _check_round_trip(self, layout, index_page_size, packed_fp8):
        device = torch.device("npu", torch.npu.current_device())
        target = make_buffer_info(device, index_page_size, packed_fp8)
        drafts = tuple(
            make_buffer_info(device, index_page_size, packed_fp8) for _ in range(2)
        )
        pool = MLATokenToKVPoolHost(
            target,
            host_to_device_ratio=0,
            host_size=0,
            page_size=PAGE_SIZE,
            layout=layout,
            draft_buffer_infos=drafts,
            device_capacity_tokens=DEVICE_PAGES * PAGE_SIZE,
            host_token_capacity=HOST_PAGES * PAGE_SIZE,
            start_layer=0,
            end_layer=1,
            target_layer_num=1,
        )
        self.addCleanup(pool.destroy)

        expected_pages = []
        for pool_id, draft in enumerate(drafts, start=1):
            buffers = draft.buffers
            key = buffers.index_k[:, SRC_PAGE]
            expected_key = (
                (torch.arange(key.numel()).reshape(key.shape) % 31) + pool_id * 32
            ).to(key.dtype)
            key.copy_(expected_key)
            expected_scale = None
            if buffers.index_scales is not None:
                scale = buffers.index_scales[:, SRC_PAGE]
                expected_scale = (
                    torch.arange(scale.numel(), dtype=scale.dtype).reshape(scale.shape)
                    + pool_id * 1000
                )
                scale.copy_(expected_scale)
            expected_pages.append((expected_key, expected_scale))

        offsets = torch.arange(PAGE_SIZE, device=device)
        src = offsets + SRC_PAGE * PAGE_SIZE
        host = offsets + HOST_PAGE * PAGE_SIZE
        dst = offsets + DST_PAGE * PAGE_SIZE

        pool.backup_from_device_all_layer(None, host, src, "kernel_ascend")
        torch.npu.synchronize()

        # Simulate device eviction and restore to a different physical page.
        for draft in drafts:
            draft.buffers.index_k.zero_()
            if draft.buffers.index_scales is not None:
                draft.buffers.index_scales.zero_()
        for pool_id in range(1, len(drafts) + 1):
            pool.load_to_device_per_layer(
                None, host, dst, pool_id, "kernel_ascend", is_draft=True
            )

        torch.npu.synchronize()
        for draft, expected in zip(drafts, expected_pages):
            for device_buffer, expected_page in zip(
                (draft.buffers.index_k, draft.buffers.index_scales), expected
            ):
                if expected_page is None:
                    continue
                expected_buffer = torch.zeros(
                    device_buffer.shape, dtype=device_buffer.dtype
                )
                expected_buffer[:, DST_PAGE].copy_(expected_page)
                torch.testing.assert_close(
                    device_buffer.cpu(), expected_buffer, rtol=0, atol=0
                )


if __name__ == "__main__":
    unittest.main()
