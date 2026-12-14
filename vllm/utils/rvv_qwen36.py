# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import os
import platform
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm.config import ModelConfig

RVV_QWEN36_WORKER = "vllm.v1.worker.cpu.rvv.rvv_worker.RVVCPUWorker"


def bundled_qwen36_library_paths() -> tuple[Path, Path]:
    package = Path(__file__).resolve().parents[1]
    return package / "rvv_qwen36.so", package / "rvv_moe_router.so"


def supports_qwen36_rvv_hardware(library: Path) -> bool:
    if platform.machine() != "riscv64":
        return False
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text()
        isas = [
            value.strip().split("_")
            for key, _, value in (line.partition(":") for line in cpuinfo.splitlines())
            if key.strip() == "isa" and value
        ]
        required = {"zvbb", "zvfbfwma"}
        if not isas or not all(required.issubset(isa) for isa in isas):
            return False
        tile = ctypes.CDLL(str(library)).rvv_bf16_tile
        tile.argtypes = []
        tile.restype = ctypes.c_long
        return tile() == 16
    except (OSError, AttributeError):
        return False


def supports_qwen36_rvv_model(model: "ModelConfig") -> bool:
    text = model.hf_text_config
    return (
        model.architecture == "Qwen3_5MoeForConditionalGeneration"
        and model.runner_type == "generate"
        and model.dtype == torch.bfloat16
        and model.quantization is None
        and (
            model.multimodal_config is None
            or (
                model.multimodal_config.language_model_only
                and not model.multimodal_config.enable_mm_embeds
            )
        )
        and text.model_type == "qwen3_5_moe_text"
        and text.hidden_size == 2048
        and text.num_experts == 256
        and text.num_experts_per_tok == 8
        and text.moe_intermediate_size == 512
        and text.linear_key_head_dim == text.linear_value_head_dim == 128
        and text.linear_num_key_heads == 16
        and text.linear_num_value_heads == 32
        and text.linear_conv_kernel_dim == 4
    )


def bundled_qwen36_available(model: "ModelConfig") -> bool:
    library, router = bundled_qwen36_library_paths()
    return (
        supports_qwen36_rvv_model(model)
        and library.is_file()
        and router.is_file()
        and "RVV_CPU_LIBRARY" not in os.environ
        and "RVV_MOE_ROUTER_LIBRARY" not in os.environ
        and supports_qwen36_rvv_hardware(library)
    )
