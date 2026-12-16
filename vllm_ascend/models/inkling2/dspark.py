# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Eager Ascend execution for the Inkling 2 Mini DSpark draft."""

import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.ir.ops import rms_norm
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.models.inkling2.configs import Inkling2DSparkConfig
from vllm.models.inkling2.nvidia.dspark import Inkling2DSparkModel, Inkling2MarkovHead

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend


class DraftRMSNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width), requires_grad=False)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x.float(), self.weight.float(), self.eps).to(self.weight.dtype)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    left, right = x.float().chunk(2, dim=-1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1).to(x.dtype)


def _attend_block(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    groups = query.shape[1] // key.shape[1]
    queries = query.float().transpose(0, 1)
    keys = key.repeat_interleave(groups, dim=1).float().permute(1, 2, 0)
    values = value.repeat_interleave(groups, dim=1).float().transpose(0, 1)
    scores = torch.bmm(queries, keys) * query.shape[-1] ** -0.5
    return torch.bmm(scores.softmax(dim=-1), values).transpose(0, 1).to(query.dtype)


class DraftAttention(nn.Module):
    def __init__(self, config: Inkling2DSparkConfig, local: bool, prefix: str) -> None:
        super().__init__()
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.block = config.draft_block_size
        self.window = config.sliding_window_size if local else None
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.num_heads,
            self.num_kv_heads,
            bias=False,
            prefix=f"{prefix}.qkv_proj",
        )
        self.kv_proj_ctx = MergedColumnParallelLinear(
            config.hidden_size, [self.kv_size] * 2, bias=False, prefix=f"{prefix}.kv_proj_ctx"
        )
        self.o_proj = RowParallelLinear(self.q_size, config.hidden_size, bias=False, prefix=f"{prefix}.o_proj")
        self.q_norm = DraftRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = DraftRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm_ctx = DraftRMSNorm(self.head_dim, config.rms_norm_eps)
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            per_layer_sliding_window=self.window,
            prefix=f"{prefix}.attn",
            attn_backend=AscendAttentionBackend,
        )

    def _cache(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        pair = self.attn.kv_cache
        if not len(pair) or not pair[0].numel():
            return None
        key, value = pair
        if self.attn.impl.use_bnsd_kv_cache:
            return key.transpose(1, 2), value.transpose(1, 2)
        return key, value

    @staticmethod
    def _write(cache: tuple[torch.Tensor, torch.Tensor], key, value, slots) -> None:
        block_size = cache[0].shape[1]
        active = slots >= 0
        slots = slots[active].long()
        pages, offsets = slots // block_size, slots % block_size
        cache[0][pages, offsets] = key[: len(active)][active]
        cache[1][pages, offsets] = value[: len(active)][active]

    def forward(self, x: torch.Tensor, positions: torch.Tensor, rotary: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.qkv_proj(x)
        query, key, value = (
            part.unflatten(-1, (-1, self.head_dim))
            for part in qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        )
        cos, sin = rotary[positions.long(), None].float().chunk(2, dim=-1)
        query = _rope(self.q_norm(query), cos, sin)
        key = _rope(self.k_norm(key), cos, sin)
        out = torch.zeros_like(query)
        cache = self._cache()
        metadata = get_forward_context().attn_metadata
        if cache is not None and isinstance(metadata, dict):
            md = metadata[self.attn.layer_name]
            self._write(cache, key, value, md.slot_mapping[: len(x)])
            block_size = cache[0].shape[1]
            for request, length in enumerate(md.seq_lens_list[: len(x) // self.block]):
                if length < self.block:
                    continue
                first = max(0, length - self.block - self.window) if self.window is not None else 0
                cache_positions = torch.arange(first, length, device=query.device)
                pages = md.block_tables[request, cache_positions // block_size].long()
                offsets = cache_positions % block_size
                rows = slice(request * self.block, (request + 1) * self.block)
                out[rows] = _attend_block(query[rows], cache[0][pages, offsets], cache[1][pages, offsets])
        return self.o_proj(out.flatten(1))[0]

    def store_context_kv(self, x, positions, rotary, slots) -> None:
        cache = self._cache()
        if cache is None or slots is None:
            return
        kv, _ = self.kv_proj_ctx(x)
        key, value = (part.unflatten(-1, (-1, self.head_dim)) for part in kv.chunk(2, dim=-1))
        cos, sin = rotary[positions.long(), None].float().chunk(2, dim=-1)
        self._write(cache, _rope(self.k_norm_ctx(key), cos, sin), value, slots)


class DraftMLP(nn.Module):
    def __init__(self, config: Inkling2DSparkConfig, prefix: str) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size, [config.intermediate_size] * 2, bias=False, prefix=f"{prefix}.gate_up_proj"
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size, config.hidden_size, bias=False, prefix=f"{prefix}.down_proj"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x)[0].float().chunk(2, dim=-1)
        return self.down_proj((F.silu(gate) * up).to(x.dtype))[0]


class DraftLayer(nn.Module):
    def __init__(self, config: Inkling2DSparkConfig, local: bool, prefix: str) -> None:
        super().__init__()
        self.input_layernorm = DraftRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = DraftRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.dflare_norm = DraftRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = DraftAttention(config, local, f"{prefix}.self_attn")
        self.mlp = DraftMLP(config, f"{prefix}.mlp")

    def forward(self, x, residual, positions, rotary):
        if residual is None:
            residual = x.float()
        else:
            residual = residual.float() + x.float()
        x = self.self_attn(self.input_layernorm(residual), positions, rotary)
        residual = residual.bfloat16().float() + x.float()
        return self.mlp(self.post_attention_layernorm(residual)), residual.bfloat16()


class DraftMarkovHead(Inkling2MarkovHead):
    def __init__(self, config: Inkling2DSparkConfig) -> None:
        super().__init__(config)
        self.dflare_norm = DraftRMSNorm(config.hidden_size, config.rms_norm_eps)

    def fold(self, lm_head_weight: torch.Tensor) -> None:
        # The reference folds in FP64. Keep that calculation on the host.
        head = lm_head_weight.cpu()
        projection = self.hidden_out.weight.cpu().double()
        bias = self.hidden_out.bias.cpu().double()
        if self.fold_weight is None or self.fold_bias is None:
            self.fold_weight = lm_head_weight.new_empty((len(head), self.markov_rank))
            self.fold_bias = lm_head_weight.new_empty(len(head))
        for begin in range(0, len(head), 4096):
            rows = slice(begin, begin + 4096)
            weights = head[rows].double()
            self.fold_weight[rows].copy_((weights @ projection).bfloat16())
            self.fold_bias[rows].copy_((weights @ bias).bfloat16())

    def context(self, hidden: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        hidden = hidden.view(len(features), -1, features.shape[-1]).transpose(0, 1)
        inputs = torch.cat((hidden, features.expand_as(hidden)), dim=-1)
        return F.linear(inputs.float(), self.rnn_proj.weight[:, 2 * self.markov_rank :].float(), self.rnn_bias)

    def step(self, state, tokens, context):
        inputs = torch.cat((state, self.markov_w1(tokens)), dim=-1)
        projection = self.rnn_proj.weight[:, : 2 * self.markov_rank]
        gate, candidate, latent = (F.linear(inputs.float(), projection.float()) + context).bfloat16().chunk(3, dim=-1)
        gate = gate.sigmoid()
        state = gate * state + (1 - gate) * candidate.tanh()
        return state, F.linear(latent.tanh(), self.fold_weight, self.fold_bias)


class DraftDecoder(nn.Module):
    def __init__(self, config: Inkling2DSparkConfig, max_model_len: int, prefix: str) -> None:
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            DraftLayer(config, index in config.local_layer_ids, f"{prefix}.layers.{index}")
            for index in range(config.num_hidden_layers)
        )
        self.norm = DraftRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.markov_head = DraftMarkovHead(config)
        self.fuse_weight = nn.Parameter(
            torch.empty(config.num_hidden_layers + 1, len(config.target_layer_ids)), requires_grad=False
        )
        self.mask_embed = nn.Parameter(torch.empty(config.hidden_size), requires_grad=False)
        self.register_buffer("fuse_alpha", torch.empty_like(self.fuse_weight), persistent=False)
        self.cos_sin_cache = get_rope(
            config.head_dim,
            max_position=max_model_len + config.draft_block_size,
            rope_parameters={"rope_type": "default", "rope_theta": config.rope_theta},
            dtype=torch.float32,
        ).cos_sin_cache
        self.embed_tokens = None
        self.embed_anchor = None

    def mix(self, features, row, norm):
        alpha = self.fuse_alpha[row].float()
        mixed = features[:, : self.config.hidden_size].float() * alpha[0]
        for tap, feature in enumerate(features.split(self.config.hidden_size, dim=-1)[1:], start=1):
            mixed = mixed + feature.float() * alpha[tap]
        return norm(mixed)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        block = self.config.draft_block_size
        ids = input_ids.view(-1, block)
        x = self.mask_embed.expand(len(ids), block, -1).clone()
        x[:, 0] = self.embed_anchor(ids[:, 0].contiguous())
        x = x.flatten(0, 1)
        residual = None
        for layer in self.layers:
            x, residual = layer(x, residual, positions, self.cos_sin_cache)
        return self.norm(residual.float() + x.float())


class AscendInkling2DSparkModel(Inkling2DSparkModel):
    """Reuse the upstream draft checkpoint loader and context-KV interface."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        spec = vllm_config.speculative_config
        assert spec is not None
        config = spec.draft_model_config.hf_config
        assert isinstance(config, Inkling2DSparkConfig)
        if spec.num_speculative_tokens != config.draft_block_size - 1:
            raise ValueError(f"Inkling2 DSpark requires {config.draft_block_size - 1} speculative tokens")
        max_model_len = vllm_config.model_config.max_model_len
        if max_model_len > config.max_position_embeddings:
            raise ValueError(f"Inkling2 DSpark supports up to {config.max_position_embeddings} positions")
        self.config = config
        self.model = DraftDecoder(config, max_model_len, f"{prefix}model")
        self.lm_head = None
        self.register_buffer("draft_head_weight", None, persistent=False)

    @torch.no_grad()
    def attach_target(self, target_model: nn.Module) -> None:
        self.model.embed_anchor = target_model.embed_input_ids
        self.get_target_draft_head = target_model.get_dspark_lm_head_weight
        self.model.markov_head.rnn_bias = torch.empty_like(self.model.markov_head.rnn_proj.bias, dtype=torch.float32)
        self.refresh_derived_weights()

    @torch.no_grad()
    def refresh_derived_weights(self) -> None:
        weight = self.get_target_draft_head()
        if self.draft_head_weight is None:
            self.draft_head_weight = weight
        else:
            self.draft_head_weight.copy_(weight)
        head = self.model.markov_head
        head.fold(self.draft_head_weight)
        head.rnn_bias.copy_(head.rnn_proj.bias)
        self.model.fuse_alpha.copy_(self.model.fuse_weight.float().softmax(dim=-1))

    def compute_base_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden_states, self.draft_head_weight)

    def markov_logits(self, base_logits: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        logits = (base_logits + bias).float()
        cap = self.config.final_logit_softcapping
        if cap:
            logits = (logits / cap).tanh() * cap
        return logits[:, : self.config.vocab_size].to(base_logits.dtype)

    def markov_argmax(self, base_logits: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        logits = self.markov_logits(base_logits, bias)
        return torch.where(logits.isnan(), -torch.inf, logits).argmax(dim=-1)
