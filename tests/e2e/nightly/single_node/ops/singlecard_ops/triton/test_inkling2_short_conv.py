# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_device_config
from vllm_ascend.device.hardware import AscendDeviceType

PAGE_SIZE = 16
HEADS = 5
WIDTH = 128
TAPS = 4
OFFSET = 8


@pytest.mark.parametrize("rows", [16, 17])
@pytest.mark.parametrize("dynamic_weights", [False, True])
def test_inkling2_short_conv(rows, dynamic_weights, monkeypatch):
    if get_device_config()._device_type != AscendDeviceType.A5:
        pytest.skip("Inkling 2 Mini short convolution requires Ascend A5.")

    from vllm.models.inkling2.nvidia import sconv as upstream_sconv
    from vllm.models.inkling2.nvidia.ops import conv_mix

    from vllm_ascend.patch.worker.inkling2_mini import eager, sconv

    reference = eager.short_conv
    fallback_calls = []

    def track_fallback(*args, **kwargs):
        fallback_calls.append(1)
        return reference(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(eager, "short_conv", track_fallback)
        patch.setattr(upstream_sconv, "short_conv", upstream_sconv.short_conv)
        patch.setattr(conv_mix, "short_conv", conv_mix.short_conv)
        sconv.install()
        candidate = eager.short_conv

    rng = torch.Generator().manual_seed(42)

    def sample(*shape):
        return (torch.randint(-8, 9, shape, generator=rng).float() / 16).bfloat16()

    channels = HEADS * WIDTH
    requests = torch.arange(rows, dtype=torch.int32) // 2
    starts = requests * 2
    blocks = torch.arange(2 * (int(requests[-1]) + 1), dtype=torch.int32).reshape(-1, 2)
    cache = sample(blocks.numel(), HEADS, PAGE_SIZE, OFFSET + WIDTH + 8)
    weight = sample(TAPS, channels) if dynamic_weights else sample(channels, TAPS)

    def inputs(replay=False):
        page_table = blocks.flip(-1).contiguous() if replay else blocks
        positions = torch.arange(rows, dtype=torch.int64) % 2 + PAGE_SIZE - int(replay)
        slots = page_table[requests.long(), positions // PAGE_SIZE].long() * PAGE_SIZE + positions % PAGE_SIZE
        if replay:
            positions[-1] = slots[-1] = -1
        return {
            "x": sample(rows, channels),
            "weight": weight,
            "cache": cache.clone(),
            "pos": positions,
            "blocks": page_table,
            "seq": requests,
            "slots": slots,
            "starts": starts,
            "addend": sample(rows, channels),
            "residual": sample(rows, channels),
            "dynamic": sample(rows, HEADS * TAPS) if dynamic_weights else None,
        }

    device = torch.device("npu", torch.npu.current_device())
    initial = inputs()
    npu = {name: tensor.to(device) if tensor is not None else None for name, tensor in initial.items()}
    out = torch.empty_like(npu["x"])

    def run():
        candidate(**npu, offset=OFFSET, width=WIDTH, out=out)

    def check(cpu):
        expected = reference(**cpu, offset=OFFSET, width=WIDTH)
        torch.testing.assert_close(out.cpu().float(), expected.float(), rtol=0.008, atol=0.002)
        assert torch.equal(npu["cache"].cpu(), cpu["cache"])

    run()
    check(initial)
    assert len(fallback_calls) == int(rows == 17)
    if rows == 17:
        return

    npu["cache"].copy_(cache)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()

    for _ in range(2):
        updated = inputs(replay=True)
        for name, tensor in updated.items():
            if tensor is not None:
                npu[name].copy_(tensor)
        graph.replay()
        torch.npu.synchronize()
        check(updated)
    assert not fallback_calls
