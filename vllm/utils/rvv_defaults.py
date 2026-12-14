# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Runtime defaults for the bundled single-worker Qwen3.6 BF16 backend."""

import os
from dataclasses import dataclass
from pathlib import Path


def rvv_enabled(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1, got {value!r}")
    return value == "1"


def pacc_enabled(library: Path, *, optimized: bool) -> bool:
    """Auto-select the bundled accelerator on EVB2. Explicit requests fail
    in the backend if the library or device access is unavailable.
    """
    if "RVV_PACC" in os.environ:
        return rvv_enabled("RVV_PACC", False)
    return (
        optimized
        and library.is_file()
        and all(Path(f"/dev/pacc{i}").is_char_device() for i in range(4))
    )


@dataclass(frozen=True)
class RVVDefaults:
    decoder: bool
    gate: bool
    down: bool
    blocked: bool
    checkpoints: bool
    gdn_projection: bool
    attn_projection: bool
    lm_codec: bool
    greedy: bool
    mmap: bool

    @classmethod
    def resolve(cls, library, *, optimized: bool, fp32_state: bool, aligned: bool):
        def enable(name: str, *symbols: str, requires: bool = True) -> bool:
            missing = [s for s in symbols if not hasattr(library, s)]
            if not rvv_enabled(name, optimized and requires and not missing):
                return False
            if not requires:
                raise ValueError(f"{name} requires a compatible RVV configuration")
            if missing:
                raise ValueError(f"{name} requires {', '.join(missing)}")
            return True

        codec = (
            "rvv_plan_12bit_weights",
            "rvv_encode_12bit_weights",
            "rvv_encode_packed_gate_32",
        )
        expert = (*codec, "rvv_moe_paired_codec_bf16", "rvv_moe_layer_codec_bf16")
        decoder = enable(
            "RVV_DECODER_LAYER",
            "rvv_full_attention_input_bf16",
            "rvv_full_attention_output_bf16",
            "rvv_gdn_moe_decoder_bf16",
        )
        blocked = enable(
            "RVV_GDN_BLOCKED_STATE",
            "rvv_gdn_set_blocked_state",
            "rvv_gdn_reorder_state_slots",
            requires=fp32_state,
        )
        return cls(
            decoder=decoder,
            gate=enable(
                "RVV_PACKED_GATE_CODEC",
                *expert,
                "rvv_moe_batch_layer_compact_codec_bf16",
                *(("rvv_gdn_moe_chain_compact_codec_bf16",) if decoder else ()),
            ),
            down=enable(
                "RVV_PACKED_DOWN_CODEC",
                *expert,
                "rvv_moe_batch_layer_tile_codec_bf16",
                "rvv_moe_packed_down_codec_bf16",
                *(("rvv_gdn_moe_chain_tile_codec_bf16",) if decoder else ()),
            ),
            blocked=blocked,
            checkpoints=enable(
                "RVV_GDN_PREFILL_CHECKPOINT",
                "rvv_gdn_recurrent_bf16",
                "rvv_gdn_conv_bf16",
                requires=blocked and aligned,
            ),
            gdn_projection=enable(
                "RVV_GDN_PROJECTION_CODEC",
                *codec,
                "rvv_gdn_moe_chain_projection_codec_bf16",
                requires=decoder,
            ),
            attn_projection=enable(
                "RVV_ATTN_PROJECTION_CODEC",
                *codec,
                "rvv_full_attention_input_codec_bf16",
                "rvv_full_attention_output_codec_bf16",
                requires=decoder,
            ),
            lm_codec=enable(
                "RVV_LM_HEAD_CODEC",
                *codec,
                "rvv_lm_head_gemv_codec",
                "rvv_lm_head_gemm_codec",
            ),
            greedy=enable(
                "RVV_LM_HEAD_GREEDY",
                "rvv_prepare_lm_head_greedy_bf16",
                "rvv_lm_head_greedy_bf16",
            ),
            mmap=rvv_enabled("RVV_MMAP_EXPERTS", optimized),
        )
