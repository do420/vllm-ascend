# SPDX-License-Identifier: Apache-2.0
"""Device-side KV cache updates and paged decode for Inkling 2 Mini."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _write_kv_kernel(
    keys_ptr,
    values_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slots_ptr,
    k0,
    k1,
    k2,
    v0,
    v1,
    v2,
    b0,
    b1,
    b2,
    b3,
    PAGE: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    slot = tl.load(slots_ptr + row).to(tl.int64)
    valid = (slot >= 0) & (col < HEADS * WIDTH)
    head, channel = col // WIDTH, col % WIDTH
    k = tl.load(keys_ptr + row * k0 + head * k1 + channel * k2, valid, 0)
    v = tl.load(values_ptr + row * v0 + head * v1 + channel * v2, valid, 0)
    destination = (slot // PAGE) * b0 + (slot % PAGE) * b1 + head * b2 + channel * b3
    tl.store(key_cache_ptr + destination, k, valid)
    tl.store(value_cache_ptr + destination, v, valid)


def write_kv(keys, values, key_cache, value_cache, slots):
    """Write [token, head, width] K/V in place to matching strided cache views.

    The views have shape [page, offset, head, width] and the same strides.
    Negative slots are padded rows and leave the cache untouched.
    """
    rows, heads, width = keys.shape
    _write_kv_kernel[(rows, triton.cdiv(heads * width, 512))](
        keys,
        values,
        key_cache,
        value_cache,
        slots,
        *keys.stride(),
        *values.stride(),
        *key_cache.stride(),
        key_cache.shape[1],
        heads,
        width,
        512,
        num_warps=4,
    )


@triton.jit
def _decode_part_kernel(
    q_ptr,
    relative_ptr,
    key_cache_ptr,
    value_cache_ptr,
    positions_ptr,
    slots_ptr,
    requests_ptr,
    blocks_ptr,
    parts_ptr,
    q0,
    q1,
    q2,
    r0,
    r1,
    r2,
    k0,
    k1,
    k2,
    k3,
    table_stride,
    PAGE: tl.constexpr,
    HEADS: tl.constexpr,
    REPEATS: tl.constexpr,
    WIDTH: tl.constexpr,
    REL: tl.constexpr,
    WINDOW: tl.constexpr,
    SPLITS: tl.constexpr,
    STRIDED: tl.constexpr,
    TILE_K: tl.constexpr,
    SCALE: tl.constexpr,
):
    query = tl.program_id(0)
    split = tl.program_id(1)
    row, head = query // HEADS, query % HEADS
    request = tl.load(requests_ptr + row).to(tl.int64)
    position = tl.load(positions_ptr + row)
    slot = tl.load(slots_ptr + row)
    first = tl.maximum(position - WINDOW + 1, 0) if WINDOW else 0
    channel = tl.arange(0, WIDTH)
    query_vec = tl.load(q_ptr + row * q0 + head * q1 + channel * q2).to(tl.float32)
    begin = first + split * TILE_K
    end = position + 1 if STRIDED else begin + 1
    maximum = tl.full((), -1.0e30, tl.float32)
    total = tl.full((), 0.0, tl.float32)
    mixed = tl.full((WIDTH,), 0.0, tl.float32)
    for tile in range(begin, end, SPLITS * TILE_K):
        key_pos = tile + tl.arange(0, TILE_K)
        valid = (request >= 0) & (slot >= 0) & (key_pos <= position)
        page = tl.load(blocks_ptr + request * table_stride + key_pos // PAGE, valid, 0).to(tl.int64)
        addresses = page * k0 + (key_pos % PAGE) * k1 + (head // REPEATS) * k2
        cache_offset = addresses[:, None] + channel[None, :] * k3
        keys = tl.load(key_cache_ptr + cache_offset, valid[:, None], 0).to(tl.float32)
        distance = position - key_pos
        bias = tl.load(relative_ptr + row * r0 + head * r1 + distance * r2, valid & (distance < REL), 0).to(tl.float32)
        score = tl.sum(keys * query_vec[None, :], axis=1) * SCALE + bias
        score = tl.where(valid, score, -1.0e30)
        next_max = tl.maximum(maximum, tl.max(score, axis=0))
        weight = tl.where(valid, tl.exp(score - next_max), 0.0)
        values = tl.load(value_cache_ptr + cache_offset, valid[:, None], 0).to(tl.float32)
        old_scale = tl.exp(maximum - next_max)
        mixed = mixed * old_scale + tl.sum(weight[:, None] * values, axis=0)
        total = total * old_scale + tl.sum(weight, axis=0)
        maximum = next_max
    part = parts_ptr + (query * SPLITS + split) * (WIDTH + 2)
    tl.store(part + channel, mixed)
    tl.store(part + WIDTH, maximum)
    tl.store(part + WIDTH + 1, total)


@triton.jit
def _decode_join_kernel(
    parts_ptr,
    sinks_ptr,
    output_ptr,
    s0,
    s1,
    o0,
    o1,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    SPLITS: tl.constexpr,
):
    query = tl.program_id(0)
    row, head = query // HEADS, query % HEADS
    channel = tl.arange(0, WIDTH)
    split = tl.arange(0, SPLITS)
    part = parts_ptr + (query * SPLITS + split) * (WIDTH + 2)
    sink = tl.load(sinks_ptr + row * s0 + head * s1).to(tl.float32)
    maxima = tl.load(part + WIDTH)
    denom = tl.load(part + WIDTH + 1)
    largest = tl.maximum(tl.max(maxima, axis=0), sink)
    scale = tl.exp(maxima - largest)
    total = tl.sum(denom * scale, axis=0) + tl.exp(sink - largest)
    weighted = tl.load(part[:, None] + channel[None, :])
    value = tl.sum(weighted * scale[:, None], axis=0) / total
    index = head * WIDTH + channel
    tl.store(output_ptr + row * o0 + index * o1, value)


def decode(
    q, relative, sinks, key_cache, value_cache, positions, slots, requests, blocks, context, window, scale, output
):
    """Decode one query per request from BF16 K/V pages on Ascend 950.

    Queries are BF16 [token, head, 128] and the cache views share the
    [page, offset, kv_head, 128] shape and strides. Positions, slots and
    requests are contiguous, and the page table is contiguous within each
    request. Negative slots or requests identify padding. BF16 relative
    logits and the attention sink enter the FP32 softmax, and the result
    is written to the caller's FP32 [token, head * 128] buffer.

    Long histories reuse the same split grid. Each split visits only the
    tiles covered by the live position and accumulates FP32 softmax statistics.
    This operation reads the cache after the caller writes the current K/V.
    """
    rows, heads, width = q.shape
    tile = 64
    # Geometric buckets avoid compiling a new kernel at every 64-token boundary.
    active_tiles = triton.cdiv(min(context, window) if window else context, tile)
    splits = triton.next_power_of_2(min(active_tiles, 128))
    parts = torch.empty((rows * heads, splits, width + 2), device=q.device, dtype=torch.float32)
    _decode_part_kernel[(rows * heads, splits)](
        q,
        relative,
        key_cache,
        value_cache,
        positions,
        slots,
        requests,
        blocks,
        parts,
        *q.stride(),
        *relative.stride(),
        *key_cache.stride(),
        blocks.stride(0),
        key_cache.shape[1],
        heads,
        heads // key_cache.shape[2],
        width,
        relative.shape[-1],
        window,
        splits,
        active_tiles > splits,
        tile,
        scale,
        num_warps=4,
        enable_fp_fusion=False,
    )
    _decode_join_kernel[(rows * heads,)](
        parts,
        sinks,
        output,
        *sinks.stride(),
        *output.stride(),
        heads,
        width,
        splits,
        num_warps=4,
        enable_fp_fusion=False,
    )
