"""Exercise the Ascend DWDP copy plan with CPU-backed peer shards."""

import unittest

import torch
from sglang.srt.hardware_backend.npu.dense_dwdp_vmm import NpuVmmShardStore
from sglang.srt.layers.communication.dense_dwdp.layout import UnitLayout
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=3, suite="extra-a-test-npu")


class TestDenseDwdpVmm(unittest.TestCase):
    def _round_trip(self, params, world, dtype=torch.float32):
        layout = UnitLayout(params, world)
        # Three units force slot reuse and a wrap from the last to the first.
        layers = [1, 4, 7]
        weights = [
            [
                (
                    torch.arange(rows * cols).reshape(rows, cols) + 10000 * u + 1000 * i
                ).to(dtype)
                for i, ((rows, cols), _) in enumerate(params)
            ]
            for u in range(len(layers))
        ]
        stores = []
        for rank in range(world):
            store = NpuVmmShardStore(
                unit_layers=layers,
                slot_numel=layout.slot_numel,
                num_slots=2,
                dtype=dtype,
                device=torch.device("cpu"),
                dummy_load=False,
            )
            store.group_rank = rank
            for u in range(len(layers)):
                store.add_unit(u, layout)
            store.shard = torch.empty(store._prepare_shards(), dtype=store.dtype)
            for u, unit in enumerate(weights):
                for i, weight in enumerate(unit):
                    store.load(u, i, weight)
            store.check_loaded()
            stores.append(store)

        for store in stores:
            store.peers = [peer.shard for peer in stores]
            store._prepare_copies()
            self.assertEqual(
                store._staging.numel() > 0, any(blocks == 0 for _, blocks in params)
            )
            resident = {}
            for u in (0, 1, 2, 0, 1):
                store.copy_unit(u, stream=None)
                resident[u % 2] = u
                # Prefetch must preserve every parameter in the other slot.
                for active in resident.values():
                    for i, expected in enumerate(weights[active]):
                        self.assertTrue(
                            torch.equal(store.param_view(active, i), expected)
                        )

    def test_kda_merged_input_and_strided_output(self):
        self._round_trip([((32, 8), 4), ((7, 8), 0)], 2)

    def test_shared_expert_gate_up_and_down(self):
        self._round_trip([((32, 8), 2), ((8, 16), 1)], 4, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
