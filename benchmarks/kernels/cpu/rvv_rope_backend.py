# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fuse the BF16 text path of CPU MRoPE for the RVV benchmark."""

import ctypes
from unittest.mock import patch

import torch


def rope_dispatch(library: ctypes.CDLL, calls: dict[str, int]):
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

    baseline = MRotaryEmbedding.forward_native
    op = library.rvv_text_rope_bf16
    op.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_long] * 8
    op.restype = ctypes.c_int

    def forward(layer, positions, query, key=None, offsets=None):
        if (
            key is None
            or offsets is not None
            or not layer.is_neox_style
            or layer.apply_rotary_emb.enable_fp32_compute
            or positions.ndim not in (1, 2)
            or (positions.ndim == 2 and positions.size(0) != 3)
            or positions.dtype != torch.int64
            or positions.device.type != "cpu"
            or positions.size(-1) == 0
            or not 0 < layer.rotary_dim <= layer.head_size
            or layer.rotary_dim % 2 != 0
            or not all(
                t.device.type == "cpu"
                and t.dtype == torch.bfloat16
                and t.ndim == 2
                and t.is_contiguous()
                and t.size(0) == positions.size(-1)
                and t.size(1) % layer.head_size == 0
                for t in (query, key)
            )
        ):
            return baseline(layer, positions, query, key, offsets)

        cache = layer._match_cos_sin_cache_dtype(query)
        if (
            cache.device.type != "cpu"
            or cache.dtype != torch.bfloat16
            or not cache.is_contiguous()
            or cache.shape[1:] != (layer.rotary_dim,)
        ):
            return baseline(layer, positions, query, key, offsets)

        q_out = torch.empty_like(query)
        k_out = torch.empty_like(key)
        if not op(
            query.data_ptr(),
            key.data_ptr(),
            cache.data_ptr(),
            positions.data_ptr(),
            q_out.data_ptr(),
            k_out.data_ptr(),
            positions.size(-1),
            query.size(1) // layer.head_size,
            key.size(1) // layer.head_size,
            layer.head_size,
            layer.rotary_dim,
            positions.stride(-1),
            positions.stride(0) if positions.ndim == 2 else 0,
            cache.size(0),
        ):
            return baseline(layer, positions, query, key, offsets)

        calls["rvv_text_rope"] = calls.get("rvv_text_rope", 0) + 1
        return q_out, k_out

    return patch.object(MRotaryEmbedding, "forward_native", forward)
