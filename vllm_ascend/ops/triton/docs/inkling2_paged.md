# Inkling 2 Mini paged KV write and decode

## Description

- **Function** — Write the current key and value rows to their scheduled cache slots.
- **Formula** — For a valid slot (s) and page size (P), write each token to page
  `s // P` at offset `s % P` in both caches.
- **Algorithm flow** — Each program processes a tile of channels for one token.
  Negative slots mask both stores.
- **Supported modes** — Ascend 950, BF16, breakable PIECEWISE replay.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `keys`, `values` | Input | Current key and value rows | BF16 | Token, head, channel |
| `key_cache`, `value_cache` | Input/output | Matching views of the owning cache | BF16 | Page, offset, head, channel |
| `slots` | Input | Physical destination for each row | Integer | Contiguous vector |

## Constraints

The cache views share their shape and strides. Both native offset-major and
transposed head-major allocations can be passed as logical offset-major views.
Every valid destination is unique within the call. The model selects the kernel
for batches of up to 16 rows with 128 channels per head. Tiled attention
consumes current K/V tensors directly and gathers its prefix from the cache.

## Origin and Differences

- **Origin** — Developed for the Inkling 2 Mini PIECEWISE graph path.
- **Differences** — Replaces host-side slot filtering and two indexed writes
  with one masked device launch per visit.

## Test Cases

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_inkling2_cache.py -k write_kv
```

## Paged decode

In single-query decode, the first kernel reads each request's global or
sliding-window keys directly through its page table. Each 64-key tile computes
FP32 score maxima, exponential sums, and weighted values. A second kernel
combines the partial results using a shared softmax maximum and includes the
attention sink in the denominator. Relative-position logits use the same
BF16 projection result as tiled attention, and the model applies the gate
to the FP32 output.

The model uses this path for decode batches eligible for the paged KV write
with up to 8192 active keys per request. Prefill and longer decode use tiled
attention. The tile count is rounded to a power of two to limit Triton
specializations across context lengths.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_inkling2_paged.py
```
