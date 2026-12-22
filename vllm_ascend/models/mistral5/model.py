# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 Nano BF16 text decoder."""

from unittest.mock import patch

import torch
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.linear import StackedColumnParallelLinear
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.models.mistral.common.layer_pattern import blocks_of_sublayers  # type: ignore[import-not-found]
from vllm.models.mistral.mistral5.nvidia import model as mistral5  # type: ignore[import-not-found]
from vllm.models.mistral.mistral5.nvidia import moe  # type: ignore[import-not-found]

from vllm_ascend.ascend_config import get_ascend_config

from .attention import NanoGDP, NanoMQA
from .moe import NanoExperts, NanoFFN
from .ops import copy_expert_shard, dequantize_expert_shard

_MAX_PENDING_EXPERT_BYTES = 64 * 1024 * 1024
# The largest E8M0 code for which the maximum FP4 magnitude (6) fits in BF16 after scaling.
_MAX_E8M0_SCALE_CODE_FOR_BF16 = 252


class AscendMistral5NanoForCausalLM(mistral5.Mistral5ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        config = vllm_config.model_config.hf_text_config
        # Upstream hard-codes the layer constructors. Scope substitutions to
        # construction until vLLM exposes factories. Dense MQA needs no indexer,
        # so give the trunk a zero-width scratch buffer without enabling SFA.
        with (
            patch.object(config, "index_topk", 0, create=True),
            patch.multiple(
                mistral5,
                MistralGDPAttention=NanoGDP,
                MistralSparseMQAAttention=NanoMQA,
                ClampedReLU2FeedForward=NanoFFN,
            ),
            patch.multiple(moe, FusedMoEFactory=NanoExperts, ClampedReLU2FeedForward=NanoFFN),
        ):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.packed_mxfp4 = get_ascend_config().enable_mxfp4_expert_gmm

    def _init_moe_metadata(self):
        # TP-only grouped experts have no FusedMoE expert map or EPLB state.
        config = self.config
        self.expert_weights = []
        self.moe_layers = [
            layer.mlp.experts for layer in self.model.layers if isinstance(layer.mlp, moe.MistralLatentMoE)
        ]
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = config.n_group
        self.num_shared_experts = config.n_shared_experts
        self.num_routed_experts = self.num_logical_experts = config.n_routed_experts
        self.num_physical_experts = self.num_local_physical_experts = config.n_routed_experts
        self.num_redundant_experts = 0

    @torch.no_grad()
    def load_weights(self, weights):
        blocks = blocks_of_sublayers(self.config.hybrid_layer_pattern)
        rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        loaded_experts = set()
        pending: dict[tuple[str, int], tuple[str, torch.Tensor | torch.Size]] = {}
        pending_bytes = 0
        params = dict(self.named_parameters())
        packed_mxfp4 = self.packed_mxfp4

        def text_weights():
            nonlocal pending_bytes
            seen = set()
            for raw_name, tensor in weights:
                name = mistral5.map_mistral5_weight_name(raw_name, blocks)
                if name is None or ".indexer." in name or name.endswith((".qscale_weight", ".qscale_act")):
                    continue
                if ".experts." not in name:
                    if name in seen:
                        raise ValueError(f"Duplicate Nano text weight {raw_name}")
                    seen.add(name)
                    if tensor.dtype not in (torch.bfloat16, torch.float32):
                        raise ValueError(f"Expected BF16 or FP32 text weight for {raw_name}, got {tensor.dtype}")
                    yield name, tensor
                    continue

                prefix, suffix = name.split(".experts.")
                expert, projection, leaf = suffix.split(".")
                destination = f"{prefix}.experts.{projection}"
                index = int(expert)
                if not 0 <= index < self.num_routed_experts:
                    raise ValueError(f"Invalid expert index in {raw_name}")
                key = (destination, index)
                previous = pending.get(key)
                if (
                    key in loaded_experts
                    or leaf not in ("weight", "weight_scale")
                    or (previous and previous[0] == leaf)
                ):
                    raise ValueError(f"Unexpected or duplicate expert tensor {raw_name}")
                shard = copy_expert_shard(tensor, projection, rank, tp_size)
                is_scale = leaf == "weight_scale"
                if packed_mxfp4:
                    dest = destination + "_scale" if is_scale else destination
                    target = params[dest][index]
                    if is_scale:
                        if shard.max().item() > _MAX_E8M0_SCALE_CODE_FOR_BF16:
                            raise ValueError(f"Invalid or potentially overflowing E8M0 scale for {raw_name}")
                        shard = shard.T.contiguous()
                    if shard.shape != target.shape:
                        raise ValueError(f"Unexpected packed shape for {raw_name}: {shard.shape}")
                    target.copy_(shard)
                    # Mark the projection loaded only after both checkpoint tensors arrive.
                    if previous is None:
                        pending[key] = (leaf, shard.shape)
                    else:
                        pending.pop(key)
                        loaded_experts.add(key)
                    continue
                target = params[destination][index]
                rows, packed_cols = shard.shape
                expanded_cols = packed_cols * (32 if is_scale else 2)
                if target.shape != (expanded_cols, rows):
                    raise ValueError(f"Unexpected {leaf} shape for {raw_name}: {shard.shape}")

                if previous is None:
                    if pending_bytes + shard.nbytes <= _MAX_PENDING_EXPERT_BYTES:
                        pending[key] = (leaf, shard)
                        pending_bytes += shard.nbytes
                    else:
                        # The final BF16 parameter already owns storage for this
                        # projection. BF16 represents every packed byte exactly.
                        target.view(-1)[: shard.numel()].copy_(shard.view(-1))
                        pending[key] = (leaf, shard.shape)
                    continue

                _, other = pending.pop(key)
                if isinstance(other, torch.Size):
                    other = target.view(-1)[: other.numel()].to(device="cpu", dtype=torch.uint8).view(other)
                else:
                    pending_bytes -= other.nbytes
                weight, scale = (other, shard) if is_scale else (shard, other)
                target.copy_(dequantize_expert_shard(weight, scale))
                loaded_experts.add(key)

        loaded = AutoWeightsLoader(self).load_weights(text_weights(), mapper=self._packed_weights_mapper())
        expected = self.num_moe_layers * self.num_routed_experts * 2
        if pending or len(loaded_experts) != expected:
            raise ValueError(
                f"Incomplete Nano expert checkpoint: loaded {len(loaded_experts)} of {expected} projections"
            )
        loaded.update(name for name, _ in loaded_experts)
        if packed_mxfp4:
            loaded.update(name + "_scale" for name, _ in loaded_experts)
        # Pixtral consumes the inner loader's result, so the outer default loader
        # cannot detect missing parameters or a partially filled QKV/conv stack.
        missing = params.keys() - loaded
        for name, module in self.named_modules():
            if isinstance(module, StackedColumnParallelLinear):
                missing.update(f"{name}.{shard}" for shard in module.pop_missing_shards())
        if missing:
            raise ValueError(f"Incomplete Nano text checkpoint, missing {sorted(missing)[:8]}")
        if packed_mxfp4:
            for module in self.modules():
                if isinstance(module, NanoExperts):
                    module.prepare_packed_weights()
        return loaded
