# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fuse small Qwen3.6 BF16 decode batches for the RVV benchmark."""

import ctypes
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from functools import cache
from itertools import groupby
from threading import local
from typing import NamedTuple
from unittest.mock import patch

import torch
from torch.nn.modules import module as nn_module

from .rvv_linear_backend import (
    reuse_prefill_projection_output,
    small_batch_limit,
)
from .rvv_moe_codec import _CodecMatrix, bind_packed_weight_codec

_EncodedWeight = tuple[_CodecMatrix, tuple[torch.Tensor, ...]] | None


class _FinalPrefillBinding(NamedTuple):
    layer: torch.nn.Module
    wrapper: Callable
    decoder: Callable


@contextmanager
def patch_final_prefill(layer, wrapper):
    """The final prefill adapter delegates ordinary decode to this decoder."""
    binding = None
    if "forward" not in vars(layer):
        binding = _FinalPrefillBinding(layer, wrapper, type(layer).forward)
    with (
        patch.object(layer, "forward", wrapper),
        patch.object(layer, "_rvv_final_prefill", binding, create=True),
    ):
        yield


def _delegates_decode(layer, decoder):
    binding = vars(layer).get("_rvv_final_prefill")
    return (
        type(binding) is _FinalPrefillBinding
        and binding.layer is layer
        and binding.wrapper is layer.forward
        and binding.decoder is decoder
        and type(layer).forward is decoder
    )


_Pair = tuple[torch.Tensor, torch.Tensor]


def _decode_outputs(hidden: torch.Tensor, pairs: list[_Pair | None]) -> _Pair:
    """Only rotate private pairs within an uninterrupted native decode."""
    pair = pairs[0] if pairs else None
    if pair is None:
        pair = torch.empty_like(hidden), torch.empty_like(hidden)
    if pairs:
        pairs[0], pairs[1] = pairs[1], pair
    return pair


class _ProjectionCodec(ctypes.Structure):
    _fields_ = [("qkvz", _CodecMatrix), ("out", _CodecMatrix)]


def _codec_prefixes(size, encoded, projections) -> tuple[tuple[int, int], ...]:
    """Count the codecs used by any completed prefix, including fallback."""
    counts = [(0, 0)]
    projected = experts = 0
    for i in range(size):
        if projections is not None:
            p = projections[i]
            projected += bool(p.qkvz.headers or p.out.headers)
        if encoded is not None:
            experts += encoded[i] is not None
        counts.append((projected, experts))
    return tuple(counts)


class _FullDecodePlan(ctypes.Structure):
    _fields_ = [
        ("weights", ctypes.c_void_p * 12),
        ("experts", ctypes.c_void_p),
        ("qkv_codec", ctypes.c_void_p),
        ("out_codec", ctypes.c_void_p),
        ("fp", ctypes.c_long * 5),
        ("eps", ctypes.c_float * 4),
    ]


class _DecoderPlan(ctypes.Structure):
    _fields_ = [
        ("norm", ctypes.c_void_p),
        ("gdn", ctypes.c_void_p),
        ("moe", ctypes.c_void_p),
        ("conv", ctypes.c_void_p),
        ("state", ctypes.c_void_p),
        ("slot_count", ctypes.c_long),
        ("conv_stride", ctypes.c_long),
        ("conv_channels", ctypes.c_long),
        ("conv_time", ctypes.c_long),
        ("state_stride", ctypes.c_long),
        ("fp_input", ctypes.c_long),
        ("fp_post", ctypes.c_long),
        ("fp_gate", ctypes.c_long),
        ("fp_router", ctypes.c_long),
        ("eps_input", ctypes.c_float),
        ("eps_post", ctypes.c_float),
        ("eps_gate", ctypes.c_float),
    ]


@contextmanager
def decoder_layer_dispatch(
    library: ctypes.CDLL,
    calls: dict[str, int],
    gdn_bindings,
    moe_bindings,
    *,
    codec=None,
    projection_codec: bool = False,
    attention_projection_codec: bool = False,
    pair_projections: dict[tuple[torch.nn.Module, bool], int] | None = None,
):
    from vllm.distributed import get_pp_group
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
    from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5Model
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    from .rvv_attention import RVVQKVGAttention

    max_batch = small_batch_limit(library)
    attn_input = library.rvv_full_attention_input_bf16
    attn_input.restype = ctypes.c_int
    attn_input.argtypes = (
        [ctypes.c_void_p] * 7 + [ctypes.c_long] * 9 + [ctypes.c_float] * 2
    )
    attn_output = library.rvv_full_attention_output_bf16
    attn_output.restype = None
    attn_output.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_long] * 2
    pair_attn_input = getattr(library, "rvv_full_attention_pair_input_bf16", None)
    pair_attn_output = getattr(library, "rvv_full_attention_pair_output_bf16", None)
    if pair_attn_input is not None and pair_attn_output is not None:
        pair_attn_input.restype = ctypes.c_int
        pair_attn_input.argtypes = (
            [ctypes.c_void_p] * 7
            + [ctypes.c_long] * 10
            + [ctypes.c_float] * 2
            + [ctypes.c_void_p]
        )
        pair_attn_output.restype = None
        pair_attn_output.argtypes = (
            [ctypes.c_void_p] * 5 + [ctypes.c_long] * 3 + [ctypes.c_void_p]
        )
    if attention_projection_codec:
        if not hasattr(library, "rvv_full_attention_input_codec_bf16") or not hasattr(
            library, "rvv_full_attention_output_codec_bf16"
        ):
            raise ValueError(
                "The RVV library does not provide the attention projection codec"
            )
        attn_codec_input = library.rvv_full_attention_input_codec_bf16
        attn_codec_output = library.rvv_full_attention_output_codec_bf16
        for encoded, raw in (
            (attn_codec_input, attn_input),
            (attn_codec_output, attn_output),
        ):
            encoded.restype = raw.restype
            encoded.argtypes = [*raw.argtypes, ctypes.c_void_p]
    batch_attention = hasattr(
        library, "rvv_full_attention_batch_input_bf16"
    ) and hasattr(library, "rvv_full_attention_batch_output_bf16")
    if batch_attention:
        batch_attn_input = library.rvv_full_attention_batch_input_bf16
        batch_attn_output = library.rvv_full_attention_batch_output_bf16
        batch_attn_input.restype = ctypes.c_int
        batch_attn_input.argtypes = (
            [ctypes.c_void_p] * 7 + [ctypes.c_long] * 11 + [ctypes.c_float] * 2
        )
        batch_attn_output.restype = None
        batch_attn_output.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_long] * 4
        attention_tile = library.rvv_bf16_tile()
    prefill_attention = (
        batch_attention
        and hasattr(library, "rvv_prepare_attention_prefill_bf16")
        and hasattr(library, "rvv_apply_attention_gate_bf16")
    )
    if prefill_attention:
        prefill_prepare = library.rvv_prepare_attention_prefill_bf16
        prefill_gate = library.rvv_apply_attention_gate_bf16
        prefill_prepare.restype = ctypes.c_int
        prefill_prepare.argtypes = (
            [ctypes.c_void_p] * 7 + [ctypes.c_long] * 10 + [ctypes.c_float] * 2
        )
        prefill_gate.restype = None
        prefill_gate.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_long] * 5
    block_op = library.rvv_gdn_moe_decoder_bf16
    block_op.restype = ctypes.c_int
    block_op.argtypes = (
        [ctypes.c_void_p] * 12 + [ctypes.c_long] * 9 + [ctypes.c_float] * 3
    )
    chain_op = getattr(library, "rvv_gdn_moe_chain_bf16", None)
    if chain_op is not None:
        chain_op.restype = ctypes.c_int
        chain_op.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_long]
    batch_chain_op = getattr(library, "rvv_gdn_moe_chain_batch_bf16", None)
    if batch_chain_op is not None:
        batch_chain_op.restype = ctypes.c_int
        batch_chain_op.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_long] * 2
    verify_chain_op = (
        getattr(library, "rvv_gdn_moe_chain_verify_bf16", None)
        if pair_projections is not None
        else None
    )
    if verify_chain_op is not None:
        verify_chain_op.restype = ctypes.c_int
        verify_chain_op.argtypes = (
            [ctypes.c_void_p] * 8
            + [ctypes.c_long, ctypes.c_long, ctypes.c_void_p, ctypes.c_long]
            + [ctypes.c_void_p] * 2
        )
    codec_chain_op = None
    # Expert codec layout values match rvv_decoder_layer.c.
    expert_layout = 0
    if codec is not None:
        if codec.compact_down:
            codec_chain_op = library.rvv_gdn_moe_chain_tile_codec_bf16
            expert_layout = 4
        elif codec.compact_gate:
            codec_chain_op = library.rvv_gdn_moe_chain_compact_codec_bf16
            expert_layout = 3
        else:
            codec_chain_op = getattr(
                library, "rvv_gdn_moe_chain_packed_codec_bf16", None
            )
            if codec_chain_op is not None:
                expert_layout = 2
            else:
                codec_chain_op = getattr(library, "rvv_gdn_moe_chain_codec_bf16", None)
                expert_layout = 1
    if codec_chain_op is not None:
        codec_chain_op.restype = ctypes.c_int
        codec_chain_op.argtypes = (
            [ctypes.c_void_p] * 8 + [ctypes.c_long] * 2 + [ctypes.c_void_p]
        )
    projection_chain_op = None
    encode_packed_gdn_out = False
    if projection_codec:
        projection_chain_op = getattr(
            library, "rvv_gdn_moe_chain_projection_codec_bf16", None
        )
        if projection_chain_op is None:
            raise ValueError(
                "The RVV library does not provide the GDN projection codec"
            )
        projection_chain_op.restype = ctypes.c_int
        projection_chain_op.argtypes = [
            *([ctypes.c_void_p] * 8),
            ctypes.c_long,
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.c_long,
            ctypes.c_void_p,
        ]
        chunked_codec = getattr(library, "rvv_gdn_has_chunked_projection_codec", None)
        if chunked_codec is not None:
            chunked_codec.argtypes = []
            chunked_codec.restype = ctypes.c_int
            encode_packed_gdn_out = bool(chunked_codec())

    original_attn = Qwen3NextAttention.forward
    qkv_workspace = local()
    packed_decode = getattr(torch.ops._C, "cpu_attn_rvv_decode_qkvg", None)
    rvv_attn = RVVQKVGAttention(calls, packed_decode)
    original_block = Qwen3_5DecoderLayer.forward
    original_model = Qwen3_5Model.forward
    gdn_plan, decode_state, gdn_silu = gdn_bindings
    moe_plan, moe_silu, sigmoid, router_pointer = moe_bindings
    if router_pointer is None or moe_silu is None or sigmoid is None:
        raise ValueError("The RVV decoder layer requires fused MoE routing")
    tables = (ctypes.c_void_p * 3)(
        gdn_silu.data_ptr(), moe_silu.data_ptr(), sigmoid.data_ptr()
    )
    model_chains = {}
    projection_weights = {}
    attention_projection_weights: dict[
        Qwen3NextAttention, tuple[_EncodedWeight, _EncodedWeight]
    ] = {}

    @cache
    def gdn_owner(layer):
        # Projection descriptors and both batch plans share this binding.
        # A replacement must use its own forward, even if it inherits KV.
        return layer.linear_attn

    def prepare_gdn_projection_weights(model, encode):
        count = size = 0
        for layer in model.modules():
            if (
                type(layer) is not Qwen3_5DecoderLayer
                or layer.layer_type != "linear_attention"
            ):
                continue
            linear = gdn_owner(layer)
            if layer.linear_attn is not linear:
                continue
            for packed in (False, True):
                plan = gdn_plan(linear, packed)
                if plan is None:
                    continue
                qkvz, *_, out = plan[0]
                if packed:
                    qkvz = qkvz.flatten(1)
                    out = out.flatten(1)
                matrices = (
                    encode(qkvz),
                    encode(out) if not packed or encode_packed_gdn_out else None,
                )
                if any(matrices):
                    descriptor = _ProjectionCodec(
                        *(
                            entry[0] if entry is not None else _CodecMatrix()
                            for entry in matrices
                        )
                    )
                    projection_weights[layer, packed] = (descriptor, matrices)
                    if pair_projections is not None:
                        pair_projections[linear, packed] = ctypes.addressof(descriptor)
                    for entry in matrices:
                        if entry is not None:
                            count += 1
                            size += sum(tensor.nbytes for tensor in entry[1])
        calls["rvv_gdn_projection_codec_matrices"] = count
        calls["rvv_gdn_projection_codec_bytes"] = size

    def prepare_projection_weights(model):
        encode = bind_packed_weight_codec(library)
        if projection_codec:
            prepare_gdn_projection_weights(model, encode)
        if attention_projection_codec:
            size = 0
            for layer in model.modules():
                if type(layer) is not Qwen3NextAttention:
                    continue
                plan = attention_plan(layer, False)
                if plan is None:
                    continue
                qkv, out, *_ = plan
                matrices = (encode(qkv), encode(out))
                if any(matrices):
                    attention_projection_weights[layer] = matrices
                    size += sum(
                        tensor.nbytes
                        for entry in matrices
                        if entry is not None
                        for tensor in entry[1]
                    )
            calls["rvv_attn_projection_codec_bytes"] = size

    @cache
    def attention_plan(layer, packed):
        rotary = layer.rotary_emb
        if (
            (layer.num_heads, layer.num_kv_heads, layer.head_dim) != (16, 2, 256)
            or layer.o_proj.tp_size != 1
            or not layer.attn_output_gate
            or layer.use_fused_qk_norm_rope_gate
            or layer.use_fused_output_gate
            or type(rotary) is not MRotaryEmbedding
            or rotary.rotary_dim != 64
            or not rotary.is_neox_style
            or rotary.apply_rotary_emb.enable_fp32_compute
            or type(layer.q_norm) is not GemmaRMSNorm
            or type(layer.k_norm) is not GemmaRMSNorm
        ):
            return None
        layout = "rvv_packed" if packed else "rvv_decode"
        in_op, out_op = (
            getattr(getattr(proj, "cpu_linear", None), layout, None)
            for proj in (layer.qkv_proj, layer.o_proj)
        )
        if in_op is None or out_op is None:
            return None
        weight_in, weight_out = in_op.weight, out_op.weight
        wq, wk = layer.q_norm.weight, layer.k_norm.weight
        shapes: tuple[tuple[int, ...], ...] = ((9216, 2048), (2048, 4096))
        if packed:
            tile = attention_tile
            shapes = tuple(((n + tile - 1) // tile, k, tile) for n, k in shapes)
        if (
            (weight_in.shape, weight_out.shape) != shapes
            or wq.shape != (256,)
            or wk.shape != (256,)
            or not all(
                t.device.type == "cpu" and t.is_contiguous()
                for t in (weight_in, weight_out, wq, wk)
            )
            or weight_in.dtype != torch.bfloat16
            or weight_out.dtype != torch.bfloat16
            or any(w.dtype not in (torch.bfloat16, torch.float32) for w in (wq, wk))
        ):
            return None
        return weight_in, weight_out, wq, wk

    def prefill_attention_buffers(like, batch):
        widths = (4096, 512, 4096)
        sizes = tuple(batch * width for width in widths)
        elements = sum(sizes)
        buffer = getattr(qkv_workspace, "attention", None)
        if buffer is None or buffer.numel() < elements:
            buffer = like.new_empty((elements,))
            qkv_workspace.attention = buffer
        return tuple(part.view(batch, -1) for part in buffer[:elements].split(sizes))

    def forward_prefill_attn(layer, positions, hidden_states, owns_workspace):
        batch = hidden_states.size(0)
        if positions.shape not in ((batch,), (3, batch)):
            return None
        plan = attention_plan(layer, True)
        if plan is None:
            return None
        _, _, wq, wk = plan
        cache_table = layer.rotary_emb._match_cos_sin_cache_dtype(hidden_states)
        if (
            cache_table.dtype != torch.bfloat16
            or cache_table.device.type != "cpu"
            or cache_table.shape[1:] != (64,)
            or not cache_table.is_contiguous()
        ):
            return None
        qkv, _ = layer.qkv_proj(hidden_states)
        prepared = False
        output_buffer = None
        if (
            qkv.shape == (batch, 9216)
            and qkv.device.type == "cpu"
            and qkv.dtype == torch.bfloat16
            and qkv.is_contiguous()
        ):
            context = (
                rvv_attn.resolve(layer.attn, rvv_attn.current(), batch, mode="prefill")
                if owns_workspace
                else None
            )
            if context is not None:
                q, k, output_buffer = prefill_attention_buffers(qkv, batch)
            else:
                q = qkv.new_empty((batch, 4096))
                k = qkv.new_empty((batch, 512))
            prepared = prefill_prepare(
                qkv.data_ptr(),
                wq.data_ptr(),
                wk.data_ptr(),
                positions.data_ptr(),
                cache_table.data_ptr(),
                q.data_ptr(),
                k.data_ptr(),
                batch,
                16,
                2,
                256,
                64,
                cache_table.size(0),
                positions.stride(-1),
                positions.stride(0) if positions.ndim == 2 else 0,
                wq.dtype == torch.float32,
                wk.dtype == torch.float32,
                layer.q_norm.variance_epsilon,
                layer.k_norm.variance_epsilon,
            )
        if prepared:
            v = qkv[:, -512:]
            gate = qkv[:, :8192].view(batch, 16, 512)[..., 256:]
        else:
            output_buffer = None
            q, k, v, gate = layer._project_qkv_gate(qkv, positions)
        if output_buffer is not None:
            assert context is not None
            attn = layer.attn
            impl, metadata, slots, _ = context
            q = q.view(batch, 16, 256)
            k = k.view(batch, 2, 256)
            v = v.view(batch, 2, 256)
            kv_cache = attn.kv_cache
            impl.do_kv_cache_update(attn, k, v, kv_cache, slots)
            impl.forward(attn, q, k, v, kv_cache, metadata, output_buffer.view_as(q))
            attn_output = output_buffer
            key = "rvv_prefill_attention_workspace"
            calls[key] = calls.get(key, 0) + 1
        else:
            attn_output = layer.attn(q, k, v)
        if (
            prepared
            and attn_output.shape == (batch, 4096)
            and attn_output.device.type == "cpu"
            and attn_output.dtype == torch.bfloat16
            and attn_output.is_contiguous()
        ):
            # The scratch result has no other consumers. The gate kernel reads
            # each input vector before replacing it with the gated values.
            gated = (
                attn_output
                if output_buffer is not None
                else torch.empty_like(attn_output)
            )
            prefill_gate(
                attn_output.data_ptr(),
                gate.data_ptr(),
                sigmoid.data_ptr(),
                gated.data_ptr(),
                batch,
                16,
                256,
                gate.stride(0),
                gate.stride(1),
            )
            count = "rvv_prefill_attention"
            calls[count] = calls.get(count, 0) + 1
        elif gate is not None:
            gated = attn_output * torch.sigmoid(gate.reshape(batch, -1))
        else:
            gated = attn_output
        output, _ = layer.o_proj(gated)
        return output

    def forward_attn(layer, positions, hidden_states):
        if (
            not isinstance(hidden_states, torch.Tensor)
            or hidden_states.ndim != 2
            or hidden_states.size(1) != 2048
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.device.type != "cpu"
            or not hidden_states.is_contiguous()
            or positions.device.type != "cpu"
            or positions.dtype != torch.int64
        ):
            return original_attn(layer, positions, hidden_states)
        batch = hidden_states.size(0)
        paired = False
        if (
            batch == 2
            and pair_projections is not None
            and pair_attn_input is not None
            and pair_attn_output is not None
        ):
            step = rvv_attn.current()
            metadata = step[1].get(layer.attn.layer_name) if step is not None else None
            paired = (
                metadata is not None
                and metadata.max_query_len == 2
                and metadata.seq_lens.numel() == 1
            )
        packed = batch > 1 and not paired
        if (
            not 1 <= batch <= max_batch
            or (packed and not batch_attention)
            or positions.shape not in ((batch,), (3, batch))
        ):
            if batch >= 512:
                linear = getattr(layer.qkv_proj, "cpu_linear", None)
                qkv_projection = getattr(linear, "rvv_packed", None)
                if qkv_projection is not None:
                    with reuse_prefill_projection_output(
                        qkv_projection, qkv_workspace
                    ) as owns_workspace:
                        if prefill_attention:
                            output = forward_prefill_attn(
                                layer, positions, hidden_states, owns_workspace
                            )
                            if output is not None:
                                return output
                        return original_attn(layer, positions, hidden_states)
            return original_attn(layer, positions, hidden_states)
        plan = attention_plan(layer, packed)
        if plan is None:
            return original_attn(layer, positions, hidden_states)
        weight_in, weight_out, wq, wk = plan
        cache_table = layer.rotary_emb._match_cos_sin_cache_dtype(hidden_states)
        if (
            cache_table.dtype != torch.bfloat16
            or cache_table.device.type != "cpu"
            or cache_table.shape[1:] != (64,)
            or not cache_table.is_contiguous()
        ):
            return original_attn(layer, positions, hidden_states)
        qkvg = torch.empty((batch, 9216), dtype=torch.bfloat16)
        input_op = batch_attn_input if packed else attn_input
        input_tail: tuple[int, ...] = (batch, positions.stride(-1)) if packed else ()
        qkv_codec, out_codec = (
            (None, None)
            if packed
            else attention_projection_weights.get(layer, (None, None))
        )
        input_codec_args: tuple[object, ...] = ()
        if paired:
            assert pair_attn_input is not None
            input_op = pair_attn_input
            input_tail = (positions.stride(-1),)
            input_codec_args = (ctypes.byref(qkv_codec[0]) if qkv_codec else None,)
        elif qkv_codec is not None:
            input_op = attn_codec_input
            input_codec_args = (ctypes.byref(qkv_codec[0]),)
        if not input_op(
            *(
                t.data_ptr()
                for t in (
                    hidden_states,
                    weight_in,
                    wq,
                    wk,
                    positions,
                    cache_table,
                    qkvg,
                )
            ),
            2048,
            16,
            2,
            256,
            64,
            cache_table.size(0),
            positions.stride(0) if positions.ndim == 2 else 0,
            wq.dtype == torch.float32,
            wk.dtype == torch.float32,
            *input_tail,
            layer.q_norm.variance_epsilon,
            layer.k_norm.variance_epsilon,
            *input_codec_args,
        ):
            return original_attn(layer, positions, hidden_states)
        attention, gate = rvv_attn.forward(layer.attn, qkvg)
        used_codec = qkv_codec is not None
        if (
            attention.shape == (batch, 4096)
            and attention.device.type == "cpu"
            and attention.dtype == torch.bfloat16
            and attention.is_contiguous()
        ):
            output = torch.empty_like(hidden_states)
            output_op = batch_attn_output if packed else attn_output
            output_tail: tuple[object, ...] = (batch, gate.stride(0)) if packed else ()
            if paired:
                assert pair_attn_output is not None
                output_op = pair_attn_output
                output_tail = (
                    gate.stride(0),
                    ctypes.byref(out_codec[0]) if out_codec else None,
                )
            elif out_codec is not None:
                output_op = attn_codec_output
                output_tail = (ctypes.byref(out_codec[0]),)
                used_codec = True
            output_op(
                *(t.data_ptr() for t in (attention, gate, weight_out, sigmoid, output)),
                4096,
                2048,
                *output_tail,
            )
        else:
            output, _ = layer.o_proj(attention * gate.sigmoid())
        if used_codec:
            key = "rvv_attn_projection_codec_layers"
            calls[key] = calls.get(key, 0) + 1
        if paired:
            key = "rvv_full_attn_pair_layer"
        else:
            key = "rvv_full_attn_batch_layer" if packed else "rvv_full_attn_layer"
        calls[key] = calls.get(key, 0) + 1
        return output

    def block_plan(layer, packed=False):
        if (
            layer.layer_type != "linear_attention"
            or layer.use_attn_reduce_scatter_for_moe
            or layer.layer_scale
            or layer.linear_attn is not gdn_owner(layer)
        ):
            return None
        return cached_block_plan(layer, packed)

    @cache
    def cached_block_plan(layer, packed):
        norms = (layer.input_layernorm, layer.post_attention_layernorm)
        if any(
            type(n) is not GemmaRMSNorm
            or n.weight.shape != (2048,)
            or not n.weight.is_contiguous()
            or n.weight.device.type != "cpu"
            or n.weight.dtype not in (torch.bfloat16, torch.float32)
            for n in norms
        ):
            return None
        gdn = gdn_plan(gdn_owner(layer), packed)
        moe = moe_plan(layer.mlp)
        if gdn is None or moe is None:
            return None
        gdn_weights, fp_gate, eps_gate = gdn
        runner, routed, _, shared_weights, router_weight, batch_weights = moe
        if packed:
            if batch_weights is None:
                return None
            router_weight, *shared_weights = batch_weights
        if shared_weights is None or router_weight is None:
            return None
        moe_weights = (
            router_weight,
            routed.w13_weight,
            routed.w2_weight,
            *shared_weights,
        )
        norm_pointers = (ctypes.c_void_p * 2)(*(n.weight.data_ptr() for n in norms))
        gdn_pointers = (ctypes.c_void_p * 7)(*(w.data_ptr() for w in gdn_weights))
        moe_pointers = (ctypes.c_void_p * 6)(*(w.data_ptr() for w in moe_weights))
        fp_types = (
            *(n.weight.dtype == torch.float32 for n in norms),
            fp_gate,
            runner.gate.out_dtype == torch.float32,
        )
        eps_types = (*(n.variance_epsilon for n in norms), eps_gate)
        return (
            runner.router,
            norm_pointers,
            gdn_pointers,
            moe_pointers,
            fp_types,
            eps_types,
        )

    def forward_block(layer, hidden_states, residual, positions, **kwargs):
        if (
            hidden_states.shape != (1, 2048)
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.device.type != "cpu"
            or not hidden_states.is_contiguous()
            or (
                residual is not None
                and (
                    residual.shape != hidden_states.shape
                    or residual.dtype != hidden_states.dtype
                    or residual.device.type != "cpu"
                    or not residual.is_contiguous()
                )
            )
        ):
            return original_block(layer, hidden_states, residual, positions, **kwargs)
        plan = block_plan(layer)
        if plan is None:
            return original_block(layer, hidden_states, residual, positions, **kwargs)
        router, norms, gdn, moe, fp_types, eps_types = plan
        if router.capture_fn is not None or router._routing_replay_out is not None:
            return original_block(layer, hidden_states, residual, positions, **kwargs)
        cache_state = decode_state(layer.linear_attn, 1)
        if cache_state is None:
            return original_block(layer, hidden_states, residual, positions, **kwargs)
        slots, conv, state, conv_strides, state_stride = cache_state
        out, residual_out = (
            torch.empty_like(hidden_states),
            torch.empty_like(hidden_states),
        )
        rc = block_op(
            hidden_states.data_ptr(),
            residual.data_ptr() if residual is not None else None,
            out.data_ptr(),
            residual_out.data_ptr(),
            norms,
            gdn,
            moe,
            tables,
            slots.data_ptr(),
            conv.data_ptr(),
            state.data_ptr(),
            router_pointer,
            min(conv.size(0), state.size(0)),
            *conv_strides,
            state_stride,
            *fp_types,
            *eps_types,
        )
        if rc == 0:
            return original_block(layer, hidden_states, residual, positions, **kwargs)
        if rc == 2:
            return layer.mlp(out), residual_out
        calls["rvv_gdn_moe_block"] = calls.get("rvv_gdn_moe_block", 0) + 1
        return out, residual_out

    full_decode = (
        expert_layout == 4
        and hasattr(library, "rvv_full_decode_begin_bf16")
        and hasattr(library, "rvv_full_decode_end_bf16")
    )
    if full_decode:
        begin = library.rvv_full_decode_begin_bf16
        end = library.rvv_full_decode_end_bf16
        begin.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_long] * 4
        end.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_long]
        begin.restype = end.restype = ctypes.c_int
    verify_begin = getattr(library, "rvv_full_verify_begin_bf16", None)
    verify_end = getattr(library, "rvv_full_verify_end_bf16", None)
    if full_decode and verify_begin is not None and verify_end is not None:
        verify_begin.argtypes = begin.argtypes
        verify_end.argtypes = end.argtypes
        verify_begin.restype = verify_end.restype = ctypes.c_int
        full_verify = True
    else:
        full_verify = False

    @cache
    def full_plan(layer, packed):
        if (
            type(layer) is not Qwen3_5DecoderLayer
            or layer.layer_type != "full_attention"
            or layer.use_attn_reduce_scatter_for_moe
            or layer.layer_scale
            or type(layer.self_attn) is not Qwen3NextAttention
            or (packed and not batch_attention)
        ):
            return None
        attn = layer.self_attn
        projections = attention_plan(attn, packed)
        moe = moe_plan(layer.mlp)
        norms = layer.input_layernorm, layer.post_attention_layernorm
        if (
            projections is None
            or moe is None
            or any(
                type(n) is not GemmaRMSNorm
                or n.weight.shape != (2048,)
                or not n.weight.is_contiguous()
                or n.weight.device.type != "cpu"
                or n.weight.dtype not in (torch.bfloat16, torch.float32)
                for n in norms
            )
        ):
            return None
        runner, routed, _, shared, gate, batch_weights = moe
        if packed:
            if batch_weights is None:
                return None
            gate, *shared = batch_weights
        if gate is None or shared is None:
            return None
        experts = routed.w13_weight, routed.w2_weight
        encoded = codec.weights(*(w.data_ptr() for w in experts))
        if encoded is None:
            return None
        qkv, out = (
            (None, None)
            if packed
            else attention_projection_weights.get(attn, (None, None))
        )
        weights = (*(n.weight for n in norms), *projections, gate, *experts, *shared)
        normalizers = (*norms, attn.q_norm, attn.k_norm)
        plan = _FullDecodePlan(
            (ctypes.c_void_p * 12)(*(w.data_ptr() for w in weights)),
            encoded,
            ctypes.addressof(qkv[0]) if qkv else None,
            ctypes.addressof(out[0]) if out else None,
            (ctypes.c_long * 5)(
                *(n.weight.dtype == torch.float32 for n in normalizers),
                runner.gate.out_dtype == torch.float32,
            ),
            (ctypes.c_float * 4)(*(n.variance_epsilon for n in normalizers)),
        )
        modules = (layer, *norms, attn, layer.mlp)
        return plan, weights, runner.router, modules, attn.rotary_emb, attn.attn

    def full_block(
        layer, hidden, residual, positions, batch, scratch, step, pairs, *, verify=False
    ):
        selected = full_plan(layer, batch > (2 if verify else 1))
        if selected is None or residual is None:
            return None
        # Within an uninterrupted native region both tensors are private
        # empty_like outputs of the already checked model input. Eager or
        # custom code retires pairs and must validate shape and dtype again.
        if not pairs and (
            hidden.shape != (batch, 2048)
            or residual.shape != hidden.shape
            or hidden.dtype != torch.bfloat16
            or residual.dtype != torch.bfloat16
            or hidden.device.type != "cpu"
            or residual.device.type != "cpu"
            or not hidden.is_contiguous()
            or not residual.is_contiguous()
        ):
            return None
        plan, _, router, modules, rotary, attention = selected
        overridden = "forward" in layer.__dict__
        if overridden:
            if not _delegates_decode(layer, forward_block):
                return None
            modules = layer.modules()
        if router.capture_fn is not None or router._routing_replay_out is not None:
            return None
        for module in modules:
            if (
                module._forward_hooks
                or module._forward_pre_hooks
                or (module is not layer and "forward" in module.__dict__)
            ):
                return None
        # Reject unsupported decode semantics before doing norm and projection.
        context = rvv_attn.resolve(
            attention, step, batch, mode="verify" if verify else "packed"
        )
        if context is None:
            return None
        if overridden:
            metadata = context[1]
            if (
                metadata.use_sdpa_prefill
                or metadata.pacc_prefill_plan is not None
                or metadata.rvv_final_kv_only
                or metadata.rvv_final_moe_rows is not None
                or metadata.rvv_final_moe_reqs is not None
            ):
                return None
        # An instance override could retain the current hidden states.
        if "_match_cos_sin_cache_dtype" in vars(rotary):
            pairs.clear()
        table = rotary._match_cos_sin_cache_dtype(hidden)
        if (
            table.dtype != torch.bfloat16
            or table.device.type != "cpu"
            or table.shape[1:] != (64,)
            or not table.is_contiguous()
        ):
            return None
        rows, skip, value = scratch
        plan_ref = ctypes.byref(plan)
        strides = positions.stride()
        skip_ptr = skip.data_ptr()
        begin_op = verify_begin if verify else begin
        end_op = verify_end if verify else end
        assert begin_op is not None and end_op is not None
        if not begin_op(
            plan_ref,
            hidden.data_ptr(),
            residual.data_ptr(),
            positions.data_ptr(),
            table.data_ptr(),
            rows.data_ptr(),
            skip_ptr,
            batch,
            table.size(0),
            strides[0] if len(strides) == 2 else 0,
            strides[-1],
        ):
            return None
        # A rejected packed call has not touched KV. The eager path can
        # run the original block from the unchanged hidden state.
        if verify:
            rvv_attn.update_and_run(attention, rows, context, value)
        elif not rvv_attn.decode(attention, rows, context, value):
            return None
        pair = _decode_outputs(hidden, pairs)
        out, res_out = pair
        status = end_op(
            plan_ref,
            value.data_ptr(),
            rows.data_ptr(),
            skip_ptr,
            out.data_ptr(),
            res_out.data_ptr(),
            tables,
            router_pointer,
            batch,
        )
        if status < 0:
            raise RuntimeError("Invalid full attention decode batch")
        key = "rvv_full_verify_blocks" if verify else "rvv_full_decode_blocks"
        calls[key] = calls.get(key, 0) + 1
        if status:
            return pair
        pairs.clear()
        return layer.mlp(out), res_out

    def prepare_chains(model, batch, packed, verify):
        groups: list[
            tuple[
                tuple[Qwen3_5DecoderLayer, ...],
                ctypes.Array[_DecoderPlan] | None,
                ctypes.Array[ctypes.c_void_p] | None,
                ctypes.Array[_ProjectionCodec] | None,
                tuple[tuple[int, int], ...],
            ]
        ] = []
        owners = []
        for gdn, group in groupby(
            model.layers, key=lambda layer: layer.layer_type == "linear_attention"
        ):
            layers = tuple(group)
            if not gdn:
                groups.append((layers, None, None, None, ()))
                continue
            entries, codecs = [], []
            for layer in layers:
                plan = block_plan(layer, packed)
                if plan is None:
                    return None
                linear = gdn_owner(layer)
                state = decode_state(linear, batch, verify=verify)
                if state is None:
                    return None
                router, norm, weights, moe, types, eps = plan
                if codec_chain_op is not None:
                    codecs.append(codec.weights(moe[1], moe[2]))
                _, conv, ssm, conv_strides, ssm_stride = state
                entries.append(
                    _DecoderPlan(
                        ctypes.addressof(norm),
                        ctypes.addressof(weights),
                        ctypes.addressof(moe),
                        conv.data_ptr(),
                        ssm.data_ptr(),
                        min(conv.size(0), ssm.size(0)),
                        *conv_strides,
                        ssm_stride,
                        *types,
                        *eps,
                    )
                )
                owners.append((layer, linear, *linear.kv_cache[:2], router))
            encoded = (ctypes.c_void_p * len(codecs))(*codecs) if any(codecs) else None
            projections = [projection_weights.get((layer, packed)) for layer in layers]
            projection_table = None
            if any(projections):
                projection_table = (_ProjectionCodec * len(layers))(
                    *(
                        entry[0] if entry is not None else _ProjectionCodec()
                        for entry in projections
                    )
                )
            groups.append(
                (
                    layers,
                    (_DecoderPlan * len(entries))(*entries),
                    encoded,
                    projection_table,
                    _codec_prefixes(len(layers), encoded, projection_table),
                )
            )
        if not owners:
            return None
        model_chains[model, packed] = groups, owners
        return groups, owners

    def forward_model(
        model, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        batch = positions.shape[-1]
        chain = batch_chain_op if batch > 1 else chain_op
        if (
            type(model) is not Qwen3_5Model
            or not model.do_not_compile
            or not 1 <= batch <= max_batch
            or chain is None
            or intermediate_tensors is not None
            or model.start_layer != 0
            or model.end_layer != len(model.layers)
            or model.aux_hidden_state_layers
            or model.use_sequence_parallel
            or not (get_pp_group().is_first_rank and get_pp_group().is_last_rank)
            or nn_module._global_forward_hooks
            or nn_module._global_forward_pre_hooks
        ):
            return original_model(
                model, input_ids, positions, intermediate_tensors, inputs_embeds
            )
        forward = get_forward_context()
        metadata = forward.attn_metadata
        if not isinstance(metadata, dict):
            return original_model(
                model, input_ids, positions, intermediate_tensors, inputs_embeds
            )
        verify = (
            verify_chain_op is not None
            and 2 <= batch <= 16
            and batch % 2 == 0
            and any(
                isinstance(meta, GDNAttentionMetadata)
                and meta.spec_uses_fixed_slots
                and meta.num_spec_decodes * 2 == batch
                for meta in metadata.values()
            )
        )
        packed = batch > (2 if verify else 1)
        plan = model_chains.get((model, packed))
        if plan is not None:
            for layer, linear, conv, ssm, _ in plan[1]:
                kv = linear.kv_cache if layer.linear_attn is linear else None
                if kv is None or len(kv) < 2 or kv[0] is not conv or kv[1] is not ssm:
                    model_chains.pop((model, False), None)
                    model_chains.pop((model, True), None)
                    plan = None
                    break
        if plan is None:
            plan = prepare_chains(model, batch, packed, verify)
        if plan is None:
            return original_model(
                model, input_ids, positions, intermediate_tensors, inputs_embeds
            )
        groups, owners = plan
        slots_by_metadata: dict[int, tuple[torch.Tensor, int, int | None]] = {}
        layer_slots = (ctypes.c_void_p * len(owners))()
        first_slots = (ctypes.c_void_p * len(owners))() if verify else None
        # Each metadata object owns one slot tensor. Distinct cache groups
        # can assign different slots to the same request.
        for index, (layer, linear, _, _, router) in enumerate(owners):
            if (
                router.capture_fn is not None
                or router._routing_replay_out is not None
                or layer._forward_hooks
                or layer._forward_pre_hooks
            ):
                return original_model(
                    model, input_ids, positions, intermediate_tensors, inputs_embeds
                )
            meta = metadata.get(linear.prefix)
            metadata_id = id(meta)
            slot = slots_by_metadata.get(metadata_id)
            if slot is None:
                state = decode_state(linear, batch, verify=verify)
                if state is None:
                    return original_model(
                        model, input_ids, positions, intermediate_tensors, inputs_embeds
                    )
                # Keep the tensor alive alongside its pointer for this step.
                indices = state[0]
                slot = slots_by_metadata[metadata_id] = (
                    indices,
                    indices.data_ptr(),
                    indices[1].data_ptr() if verify else None,
                )
            layer_slots[index] = slot[1]
            if first_slots is not None:
                first_slots[index] = slot[2]

        hidden = (
            model.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        )
        if (
            hidden.shape != (batch, 2048)
            or hidden.dtype != torch.bfloat16
            or hidden.device.type != "cpu"
            or not hidden.is_contiguous()
        ):
            return original_model(
                model, input_ids, positions, intermediate_tensors, inputs_embeds
            )
        residual = None
        use_full = (
            (
                full_verify
                if verify
                else full_decode and packed_decode is not None and batch <= 8
            )
            and positions.device.type == "cpu"
            and positions.dtype == torch.int64
            and positions.shape in ((batch,), (3, batch))
        )
        step = rvv_attn.current(forward) if use_full else None
        # Never reuse caller inputs, an earlier forward's storage or tensors
        # exposed to an eager layer, hook or MoE fallback. Clearing this list
        # disables reuse for the rest of this invocation.
        pairs: list[_Pair | None] = []
        if step is not None:
            if torch.is_inference_mode_enabled() and type(hidden) is torch.Tensor:
                pairs = [None, None]
            # Lifetime is one model invocation, including concurrent workers.
            scratch = (
                hidden.new_empty((batch, 9216)),
                torch.empty_like(hidden),
                hidden.new_empty((batch, 4096)),
            )
        chain_args = (batch,) if packed else ()
        key = "rvv_gdn_moe_batch_chain_blocks" if packed else "rvv_gdn_moe_chain_blocks"
        if verify:
            key = "rvv_gdn_moe_verify_chain_blocks"
        # GDN owners are built in chain order. Each call gets a disjoint
        # span in this invocation's slot table, even after a partial chain.
        slot_offset = 0
        for layers, entries, encoded, projections, counts in groups:
            done = 0
            if entries is not None:
                out, res_out = _decode_outputs(hidden, pairs)
                slots = ctypes.byref(layer_slots, slot_offset)
                op = codec_chain_op if encoded is not None else chain
                extra: tuple[object, ...] = (
                    (batch, encoded) if encoded is not None else chain_args
                )
                if not verify and batch > 8:
                    projections = None
                if projections is not None:
                    op = projection_chain_op
                    extra = (batch, encoded, expert_layout, projections)
                if first_slots is not None:
                    op = verify_chain_op
                    extra = (
                        batch,
                        encoded,
                        expert_layout,
                        projections,
                        ctypes.byref(first_slots, slot_offset),
                    )
                slot_offset += len(layers) * ctypes.sizeof(ctypes.c_void_p)
                assert op is not None
                done = op(
                    hidden.data_ptr(),
                    residual.data_ptr() if residual is not None else None,
                    out.data_ptr(),
                    res_out.data_ptr(),
                    entries,
                    tables,
                    slots,
                    router_pointer,
                    len(layers),
                    *extra,
                )
                if done < 0:
                    pairs.clear()
                    hidden, residual = layers[-done - 1].mlp(out), res_out
                    done = -done
                elif done:
                    hidden, residual = out, res_out
                calls[key] = calls.get(key, 0) + done
                if verify:
                    paired = "rvv_gdn_decode_pair_slots"
                    calls[paired] = calls.get(paired, 0) + done
                if projections is not None:
                    key_projection = "rvv_gdn_projection_codec_chain_blocks"
                    calls[key_projection] = (
                        calls.get(key_projection, 0) + counts[done][0]
                    )
                if encoded is not None:
                    key_codec = "rvv_moe_codec_chain_blocks"
                    calls[key_codec] = calls.get(key_codec, 0) + counts[done][1]
            for layer in layers[done:]:
                if step is not None and entries is None:
                    result = full_block(
                        layer,
                        hidden,
                        residual,
                        positions,
                        batch,
                        scratch,
                        step,
                        pairs,
                        verify=verify,
                    )
                    if result is not None:
                        hidden, residual = result
                        continue
                pairs.clear()
                hidden, residual = layer(
                    positions=positions, hidden_states=hidden, residual=residual
                )
        hidden, _ = model.norm(hidden, residual)
        return hidden

    with (
        patch.object(Qwen3NextAttention, "forward", forward_attn),
        patch.object(Qwen3_5DecoderLayer, "forward", forward_block),
        patch.object(Qwen3_5Model, "forward", forward_model)
        if chain_op is not None or batch_chain_op is not None
        else nullcontext(),
    ):
        yield (
            prepare_projection_weights
            if projection_codec or attention_projection_codec
            else None
        )
