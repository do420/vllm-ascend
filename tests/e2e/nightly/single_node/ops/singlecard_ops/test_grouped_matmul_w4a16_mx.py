# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch_npu
from vllm import ModelRegistry

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")
@pytest.mark.parametrize(("k", "n"), [(768, 1024), (1024, 768)])
def test_grouped_matmul_w4a16_mx(k, n):
    if "Mistral5ForCausalLM" not in ModelRegistry.get_supported_archs():
        pytest.skip("requires vLLM's Mistral 5 implementation")

    from vllm_ascend.models.mistral5.moe import NanoExperts, prepare_mxfp4_gmm_weight
    from vllm_ascend.models.mistral5.ops import dequantize_expert_shard

    rng = torch.Generator().manual_seed(42)
    raw = torch.randint(256, (4, n, k // 2), dtype=torch.uint8, generator=rng)
    scales = torch.randint(117, 124, (4, n, k // 32), dtype=torch.uint8, generator=rng)
    weight = prepare_mxfp4_gmm_weight(raw.npu())
    scale = scales.transpose(1, 2).contiguous().npu()
    ref = torch.stack([dequantize_expert_shard(w, s) for w, s in zip(raw, scales)]).npu()
    ends = torch.tensor([1, 1, 4, 10], device="npu", dtype=torch.int64)
    x = torch.randn(10, k, generator=rng, dtype=torch.bfloat16).npu()

    def op():
        return NanoExperts._project(x, weight, scale, ends)

    def reference():
        return torch_npu.npu_grouped_matmul(
            x=[x], weight=[ref], group_list=ends, group_list_type=0, split_item=2, group_type=0
        )[0]

    torch.testing.assert_close(op(), reference(), rtol=0, atol=0)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        y = op()
    x.neg_()
    ends.copy_(torch.tensor([0, 3, 7, 10], dtype=torch.int64))
    graph.replay()
    torch.testing.assert_close(y, reference(), rtol=0, atol=0)
