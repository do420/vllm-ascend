# SPDX-License-Identifier: Apache-2.0
"""Compare device KV updates and paged attention with direct FP32 calculations."""

import math

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.inkling2_paged import decode, write_kv

D, PAGE, REL = 128, 16, 1024


def reference(storage, k, v, q, relative, sinks, slots, positions, blocks, requests, window):
    expected = storage.clone()
    kc, vc = expected.transpose(1, 2).split(D, dim=-1)
    output = torch.zeros_like(q, dtype=torch.float32).flatten(1)
    for row, (slot, pos) in enumerate(zip(slots.tolist(), positions.tolist(), strict=True)):
        if slot < 0:
            continue
        page, off = divmod(slot, PAGE)
        kc[page, off].copy_(k[row])
        vc[page, off].copy_(v[row])
        start = max(0, pos - window + 1) if window else 0
        key_positions = torch.arange(start, pos + 1)
        pages = blocks[requests[row], key_positions // PAGE].long()
        offset = key_positions % PAGE
        raw_key = kc[pages, offset].float().repeat_interleave(q.shape[1] // k.shape[1], dim=1)
        raw_value = vc[pages, offset].float().repeat_interleave(q.shape[1] // k.shape[1], dim=1)
        distance = pos - key_positions
        bias = relative[row].float().index_select(-1, distance.clamp_max(REL - 1))
        bias.masked_fill_(distance[None, :] >= REL, 0)
        scores = torch.einsum("hd,nhd->hn", q[row].float(), raw_key) * (D**-0.5) + bias
        mixed = torch.einsum("hn,nhd->hd", scores.softmax(-1), raw_value)
        extra = (scores.logsumexp(-1) - sinks[row]).sigmoid()[:, None]
        output[row].copy_((mixed * extra).flatten())
    return expected, output


def fixture(rows, heads, kv_heads, max_context, num_requests):
    pages = math.ceil(max_context / PAGE)
    total_pages = pages * num_requests + 3
    storage = torch.randn(total_pages, kv_heads, PAGE, D * 2, dtype=torch.bfloat16) * 0.13
    blocks = torch.randperm(total_pages, dtype=torch.int32)[:-3].view(num_requests, pages)
    return {
        "storage": storage,
        "k": torch.randn(rows, kv_heads, D, dtype=torch.bfloat16) * 0.13,
        "v": torch.randn(rows, kv_heads, D, dtype=torch.bfloat16) * 0.13,
        "q": torch.randn(rows, heads, D, dtype=torch.bfloat16),
        "relative": torch.randn(rows, heads, REL, dtype=torch.bfloat16) * 0.3,
        "sinks": torch.randn(rows, heads),
        "blocks": blocks,
        "requests": torch.arange(num_requests, dtype=torch.int32).repeat_interleave(rows // num_requests),
    }


def set_positions(f, positions):
    f["positions"] = torch.tensor(positions, dtype=torch.int64)
    slots = [
        int(f["blocks"][f["requests"][row], pos // PAGE]) * PAGE + pos % PAGE if pos >= 0 else -1
        for row, pos in enumerate(positions)
    ]
    f["slots"] = torch.tensor(slots, dtype=torch.int64)


@pytest.mark.parametrize(
    ("context", "window", "num_requests", "initial", "alternate"),
    [
        (8192, 0, 1, range(4090, 4098), [*range(4095, 4102), -1]),
        (8192, 1024, 2, list(range(8184, 8188)) * 2, list(range(8188, 8192)) * 2),
        (69632, 0, 1, [8191, 8192], [65567, -1]),
    ],
    ids=("global-with-padding", "sliding-window", "long-context"),
)
def test_inkling2_paged_kv_replay(context, window, num_requests, initial, alternate):
    if not is_950():
        pytest.skip("Inkling 2 Mini is validated on Ascend A5.")

    rows, heads, kv_heads = len(initial), 24, 8
    device = torch.device("npu", torch.npu.current_device())
    torch.manual_seed(20261209)
    cpu = fixture(rows, heads, kv_heads, context, num_requests)
    set_positions(cpu, initial)
    npu = {k: v.to(device) for k, v in cpu.items()}
    kc, vc = npu["storage"].transpose(1, 2).split(D, dim=-1)
    output = torch.empty((rows, heads * D), dtype=torch.float32, device=device)
    requests = npu["requests"]

    def run():
        write_kv(npu["k"], npu["v"], kc, vc, npu["slots"])
        decode(
            npu["q"],
            npu["relative"],
            npu["sinks"],
            kc,
            vc,
            npu["positions"],
            npu["slots"],
            requests,
            npu["blocks"],
            context,
            window,
            D**-0.5,
            output,
        )

    def check(label):
        expected, wanted = reference(**cpu, window=window)
        actual = output.cpu()
        assert torch.equal(npu["storage"].cpu(), expected), f"{label} changed unexpected KV entries"
        torch.testing.assert_close(actual.float(), wanted.float(), rtol=0.01, atol=2e-4)

    run()
    check("eager")
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    # Use the same graph with different physical pages and a skipped padding row.
    cpu["blocks"] = torch.roll(cpu["blocks"], 1, dims=-1)
    set_positions(cpu, alternate)
    for name in ("blocks", "positions", "slots", "storage"):
        npu[name].copy_(cpu[name])
    graph.replay()
    torch.npu.synchronize()
    check("replay")


def test_inkling2_paged_replay_at_model_context():
    if not is_950():
        pytest.skip("Inkling 2 Mini is validated on Ascend A5.")

    device = torch.device("npu", torch.npu.current_device())
    context = 1_048_576
    key_cache = torch.zeros((3, PAGE, 1, D), dtype=torch.bfloat16, device=device)
    value_cache = torch.zeros_like(key_cache)
    value_cache[1].fill_(1)
    value_cache[2].fill_(64)
    # Reuse physical pages to exercise a full logical history within a small KV allocation.
    blocks = torch.zeros((1, context // PAGE), dtype=torch.int32, device=device)
    blocks[:, context // (2 * PAGE) :].fill_(1)
    blocks[:, -1].fill_(2)
    q = torch.zeros((1, 1, D), dtype=torch.bfloat16, device=device)
    relative = torch.zeros((1, 1, REL), dtype=torch.bfloat16, device=device)
    sinks = torch.zeros((1, 1), dtype=torch.float32, device=device)
    positions = torch.full((1,), context // 2 - 1, dtype=torch.int64, device=device)
    slots = torch.zeros_like(positions)
    requests = torch.zeros_like(positions, dtype=torch.int32)
    output = torch.empty((1, D), dtype=torch.float32, device=device)

    def run():
        decode(
            q, relative, sinks, key_cache, value_cache, positions, slots, requests, blocks, context, 0, D**-0.5, output
        )

    run()
    torch.testing.assert_close(output.cpu(), torch.zeros((1, D)))
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    positions.fill_(context - 1)
    graph.replay()
    # Equal scores give one unit of weight to every key and to the sink.
    expected = (context // 2 - PAGE + 64 * PAGE) / (context + 1)
    torch.testing.assert_close(output.cpu(), torch.full((1, D), expected), atol=1e-5, rtol=1e-5)
