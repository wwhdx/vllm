# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Qwen3.6-35B-A3B text adapter for the bundled EVB2 kernels."""

import os
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import torch

from vllm.utils.rvv_profile import RVVProfile, supports_rvv_hardware

if TYPE_CHECKING:
    from vllm.config import ModelConfig

supports_qwen36_rvv_hardware = supports_rvv_hardware
RVV_QWEN36_WORKER = "vllm.v1.worker.cpu.rvv.rvv_worker.RVVCPUWorker"
ExpertQuantization = Literal["q8", "q4"]

_QWEN36_LAYERS = (["linear_attention"] * 3 + ["full_attention"]) * 10


def rvv_expert_quantization() -> ExpertQuantization | None:
    mode = os.environ.get("RVV_EXPERT_QUANTIZATION")
    if mode is None:
        return None
    if mode not in ("q8", "q4"):
        raise ValueError("RVV_EXPERT_QUANTIZATION must be q8 or q4")
    return cast(ExpertQuantization, mode)


def bundled_qwen36_library_paths() -> tuple[Path, Path]:
    package = Path(__file__).resolve().parents[1]
    return package / "rvv_qwen36.so", package / "rvv_moe_router.so"


def supports_qwen36_rvv_model(model: "ModelConfig") -> bool:
    text = model.hf_text_config
    mm = model.multimodal_config
    return (
        model.architecture == "Qwen3_5MoeForConditionalGeneration"
        and model.runner_type == "generate"
        and model.dtype == torch.bfloat16
        and model.quantization is None
        and (mm is None or (mm.language_model_only and not mm.enable_mm_embeds))
        and getattr(text, "model_type", None) == "qwen3_5_moe_text"
        and getattr(text, "hidden_size", None) == 2048
        and getattr(text, "num_hidden_layers", None) == 40
        and getattr(text, "layer_types", None) == _QWEN36_LAYERS
        and getattr(text, "hidden_act", None) == "silu"
        and getattr(text, "num_attention_heads", None) == 16
        and getattr(text, "num_key_value_heads", None) == 2
        and getattr(text, "head_dim", None) == 256
        and getattr(text, "attn_output_gate", None) is True
        and getattr(text, "attention_bias", None) is False
        and getattr(text, "num_experts", None) == 256
        and getattr(text, "num_experts_per_tok", None) == 8
        and getattr(text, "moe_intermediate_size", None) == 512
        and getattr(text, "shared_expert_intermediate_size", None) == 512
        and getattr(text, "linear_key_head_dim", None) == 128
        and getattr(text, "linear_value_head_dim", None) == 128
        and getattr(text, "linear_num_key_heads", None) == 16
        and getattr(text, "linear_num_value_heads", None) == 32
        and getattr(text, "linear_conv_kernel_dim", None) == 4
    )


_LIBRARY, _ROUTER = bundled_qwen36_library_paths()
QWEN36 = RVVProfile(
    name="Qwen3.6-35B-A3B",
    worker_cls=RVV_QWEN36_WORKER,
    matches=supports_qwen36_rvv_model,
    library=_LIBRARY,
    router=_ROUTER,
    pacc=_LIBRARY.with_name("rvv_qwen36_pacc.so"),
    hybrid_cache=True,
)


def bundled_qwen36_available(model: "ModelConfig") -> bool:
    return QWEN36.matches(model) and QWEN36.bundled_available()
