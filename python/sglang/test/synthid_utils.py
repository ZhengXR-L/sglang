from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch

if TYPE_CHECKING:
    from sglang.srt.sampling.watermarking.synthid.algorithm import SynthIDConfig
    from sglang.srt.sampling.watermarking.synthid.state import SynthIDStatePool

SYNTHID_TEST_KEYS = tuple(range(1, 31))


def synthid_g_values(output_ids: Sequence[int], config: SynthIDConfig) -> list[float]:
    from sglang.srt.sampling.watermarking.synthid.algorithm import (
        compute_g_values_torch,
    )
    from sglang.srt.sampling.watermarking.synthid.state import SynthIDStatePool

    pool = SynthIDStatePool(config, 1, "cpu")
    slots = torch.zeros(1, dtype=torch.int64)
    keys = torch.tensor(config.keys)
    pool.seed(slots, [[]])
    g_values = []
    for token_id in output_ids:
        context_hash, watermarked = pool.current(slots)
        if watermarked.item():
            g = compute_g_values_torch(context_hash, torch.tensor([[token_id]]), keys)
            g_values.append(g.float().mean().item())
        pool.commit(slots, torch.tensor([token_id]))
    return g_values


def synthid_z_score(g_values: Sequence[float], num_keys: int) -> float:
    mean = sum(g_values) / len(g_values)
    return (mean - 0.5) * 2 * (len(g_values) * num_keys) ** 0.5


def synthid_state(pool: SynthIDStatePool) -> dict[str, torch.Tensor]:
    """A CPU copy of every state tensor of the pool."""
    return {
        name: value.to("cpu", copy=True)
        for name, value in vars(pool).items()
        if isinstance(value, torch.Tensor)
    }


def assert_synthid_state_equal(
    actual: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]
) -> None:
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert torch.equal(actual[name], value), name
