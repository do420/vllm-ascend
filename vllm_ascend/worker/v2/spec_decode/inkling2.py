# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.config import VllmConfig
from vllm.models.inkling2.speculator import Inkling2DSparkSpeculator

from vllm_ascend.utils import embedding_tp_enable, lmhead_tp_enable
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator


class AscendInkling2DSparkSpeculator(AscendDSparkSpeculator, Inkling2DSparkSpeculator):
    """Use Ascend draft metadata and the upstream Inkling recurrent sampling loop."""

    _speculator_name = "Inkling2 DSpark"
    _lmhead_tp_sample_draft_supported = False

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        parallel = vllm_config.parallel_config
        spec = vllm_config.speculative_config
        assert spec is not None
        if (
            parallel.tensor_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or spec.draft_parallel_config.tensor_parallel_size != 1
            or embedding_tp_enable()
            or lmhead_tp_enable()
        ):
            raise ValueError("Inkling2 DSpark on Ascend requires TP1, PP1, and unsharded attention and embeddings")
        if not vllm_config.model_config.enforce_eager:
            raise ValueError("Inkling2 DSpark on Ascend currently requires --enforce-eager")
        super().__init__(vllm_config, device)
