# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Access CPU attention from eager RVV model adapters."""

from collections.abc import Callable
from typing import Any, Literal

import torch
from torch.nn.modules import module as nn_module

from vllm.distributed.kv_transfer import has_kv_transfer_group
from vllm.forward_context import (
    ForwardContext,
    get_forward_context,
    is_forward_context_available,
)
from vllm.model_executor.layers.attention import Attention
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.cpu_attn import (
    CPUAttentionBackend,
    CPUAttentionBackendImpl,
    CPUAttentionMetadata,
)

_Decode = Callable[..., bool]
_Step = tuple[dict[str, Any], dict[str, Any], dict[str, torch.Tensor]]

# Implementation, current metadata, current slots, optional native decode.
_Binding = tuple[
    CPUAttentionBackendImpl, CPUAttentionMetadata, torch.Tensor, _Decode | None
]


class RVVQKVGAttention:
    """Eager RVV adapter for [Q, K, V, gate] rows with 16/2 heads of size 256.

    The model adapter owns projection, rotary embeddings and gating. Keep
    layer caches, slot mappings and scheduler tensors local to the forward.
    """

    def __init__(self, calls: dict[str, int], packed_decode: _Decode | None):
        self.calls = calls
        self.packed_decode = packed_decode
        self.original_forward = Attention.forward

    def current(self, context: ForwardContext | None = None) -> _Step | None:
        """Check process-wide dispatch constraints once per eager model forward."""
        if torch.compiler.is_compiling() or has_kv_transfer_group():
            return None
        if context is None:
            if not is_forward_context_available():
                return None
            context = get_forward_context()
        if not isinstance(context.attn_metadata, dict) or not isinstance(
            context.slot_mapping, dict
        ):
            return None
        return context.no_compile_layers, context.attn_metadata, context.slot_mapping

    def resolve(
        self,
        layer: Attention,
        step: _Step | None,
        batch: int,
        *,
        mode: Literal["packed", "decode", "prefill", "verify"] = "decode",
    ) -> _Binding | None:
        """Return a binding only when this layer may bypass Attention.forward.

        Fused blocks require packed execution before starting projection.
        Standalone decode can also use the ordinary CPU update and forward.
        """
        if step is None or type(layer) is not Attention:
            return None
        impl = layer.impl
        if (
            layer.attn_backend is not CPUAttentionBackend
            or type(impl) is not CPUAttentionBackendImpl
            or impl.attn_type != AttentionType.DECODER
            or layer.query_quant is not None
            or layer.kv_sharing_target_layer_name is not None
            or layer.kv_cache_update_bypass
            or Attention.forward is not self.original_forward
            or nn_module._global_forward_hooks
            or nn_module._global_forward_pre_hooks
            or layer._forward_hooks
            or layer._forward_pre_hooks
            or "forward" in layer.__dict__
            or impl.num_heads != 16
            or impl.num_kv_heads != 2
            or impl.head_size != 256
            or layer.head_size_v != 256
        ):
            return None
        name = layer.layer_name
        layers, per_layer, mappings = step
        if layers.get(name) is not layer:
            return None
        metadata = per_layer.get(name)
        slots = mappings.get(name)
        if (
            type(metadata) is not CPUAttentionMetadata
            or slots is None
            or metadata.num_actual_tokens != batch
            or (
                mode != "prefill"
                and metadata.max_query_len != (2 if mode == "verify" else 1)
            )
        ):
            return None
        packed = self.packed_decode
        if (
            mode in ("prefill", "verify")
            or not 1 <= batch <= 8
            or getattr(layer, "isa", None) != "rvv"
            or metadata.scheduler_metadata is None
            or not metadata.causal
            or metadata.dynamic_causal is not None
            or impl.alibi_slopes is not None
            or impl.sinks is not None
            or impl.logits_soft_cap != 0
            or impl.sliding_window != -1
            or impl.kv_cache_dtype not in ("auto", "bfloat16")
        ):
            packed = None
        if mode == "packed" and packed is None:
            return None
        if mode == "verify" and (
            not metadata.causal
            or metadata.use_sdpa_prefill
            or metadata.pacc_prefill_plan is not None
            or metadata.dynamic_causal is not None
        ):
            return None
        return impl, metadata, slots, packed

    def decode(
        self,
        layer: Attention,
        qkvg: torch.Tensor,
        binding: _Binding,
        output: torch.Tensor,
    ) -> bool:
        """A native rejection precedes the KV write. Never replay after success."""
        impl, metadata, slots, packed = binding
        if packed is None:
            return False
        if not packed(
            qkvg,
            layer.kv_cache,
            output,
            slots,
            metadata.query_start_loc,
            metadata.seq_lens,
            metadata.block_table,
            metadata.scheduler_metadata,
            impl.scale,
            impl.tiled_kv,
        ):
            return False
        calls = self.calls
        key = "rvv_full_attn_eager_decode"
        calls[key] = calls.get(key, 0) + 1
        packed_key = "rvv_full_attn_packed_decode"
        calls[packed_key] = calls.get(packed_key, 0) + 1
        return True

    def forward(
        self, layer: Attention, qkvg: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run standalone attention and return its output and the gate view."""
        batch = qkvg.size(0)
        context = self.resolve(layer, self.current(), batch)
        if context is None:
            q, k, v, gate = qkvg.split((4096, 512, 512, 4096), dim=-1)
            return layer(q, k, v), gate
        _, _, _, packed = context
        output = qkvg.new_empty((batch, 4096))
        if packed is not None and self.decode(layer, qkvg, context, output):
            return output, qkvg.narrow(1, 5120, 4096)

        self.update_and_run(layer, qkvg, context, output)
        key = "rvv_full_attn_eager_decode"
        self.calls[key] = self.calls.get(key, 0) + 1
        return output, qkvg.narrow(1, 5120, 4096)

    def update_and_run(
        self,
        layer: Attention,
        qkvg: torch.Tensor,
        binding: _Binding,
        output: torch.Tensor,
    ) -> None:
        impl, metadata, slots, _ = binding
        kv_cache = layer.kv_cache
        batch = qkvg.size(0)
        # Eager decode can resolve KV state once and run the same C++ kernels
        # in order. The opaque ops track the write dependency for compilation.
        q, k, v, _ = qkvg.split((4096, 512, 512, 4096), dim=-1)
        q = q.view(batch, 16, 256)
        k = k.view(batch, 2, 256)
        v = v.view(batch, 2, 256)
        impl.do_kv_cache_update(layer, k, v, kv_cache, slots)
        impl.forward(layer, q, k, v, kv_cache, metadata, output=output.view_as(q))
