# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Run a cache-resident GDN recurrence for compatible BF16 prefills."""

import ctypes
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import cache, wraps
from math import prod
from threading import local
from unittest.mock import patch

import torch

from benchmarks.kernels.cpu.rvv_linear_backend import (
    reuse_prefill_projection_output,
    small_batch_limit,
)


@contextmanager
def gdn_blocked_state_dispatch(library: ctypes.CDLL, calls: dict[str, int], config):
    from vllm import _cpu_ops as ops
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator

    model = config.model_config
    text = model.hf_text_config
    cache_config = config.cache_config
    _, state_dtype = MambaStateDtypeCalculator.gated_delta_net_state_dtype(
        model.dtype, cache_config.mamba_cache_dtype, cache_config.mamba_ssm_cache_dtype
    )
    if (
        text.model_type != "qwen3_5_moe_text"
        or model.dtype != torch.bfloat16
        or state_dtype != torch.float32
        or getattr(text, "linear_key_head_dim", None) != 128
        or getattr(text, "linear_value_head_dim", None) != 128
        or getattr(text, "linear_num_value_heads", None) != 32
        or config.parallel_config.world_size != 1
        or config.speculative_config is not None
        or config.kv_transfer_config is not None
    ):
        raise ValueError(
            "RVV_GDN_BLOCKED_STATE requires single-worker Qwen3.6 BF16 with "
            "32 FP32 recurrent heads of width 128, with speculative decoding "
            "and KV transfer disabled"
        )

    select = getattr(library, "rvv_gdn_set_blocked_state", None)
    reorder = getattr(library, "rvv_gdn_reorder_state_slots", None)
    if select is None or reorder is None or library.rvv_bf16_tile() != 16:
        raise ValueError("RVV_GDN_BLOCKED_STATE requires the RVV128 GDN kernels")
    select.argtypes = [ctypes.c_int]
    select.restype = ctypes.c_int
    reorder.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_long] * 5 + [ctypes.c_int]
    reorder.restype = ctypes.c_int
    active = local()

    @contextmanager
    def activate():
        previous = select(1)
        was_active = getattr(active, "blocked", False)
        active.blocked = True
        try:
            yield
        finally:
            active.blocked = was_active
            select(previous)

    @contextmanager
    def key_major(state, slots, counter):
        if not getattr(active, "blocked", False):
            yield
            return
        # CPU fallback kernels touch these slots with the original key-major
        # indexing. Restore the RVV representation before the next kernel.
        if (
            state.device.type != "cpu"
            or state.dtype != torch.float32
            or state.shape[1:] != (32, 128, 128)
            or state.stride()[1:] != (128**2, 128, 1)
        ):
            raise ValueError("Unexpected FP32 GDN state geometry")
        indices = slots.reshape(-1).to(torch.int32).unique().contiguous()
        args = (
            state.data_ptr(),
            indices.data_ptr(),
            indices.numel(),
            state.size(0),
            state.stride(0),
            state.size(1),
            state.size(2),
        )
        if not reorder(*args, 1):
            raise ValueError("Invalid RVV GDN state slots")
        try:
            calls[counter] = calls.get(counter, 0) + indices.numel()
            yield
        finally:
            if not reorder(*args, 0):
                raise RuntimeError("Failed to restore blocked GDN state")

    prefill = ops.chunk_gated_delta_rule_cpu
    decode = ops.fused_sigmoid_gating_delta_rule_update_cpu

    def prefill_fallback(*args, **kwargs):
        state = args[5] if len(args) > 5 else kwargs["initial_state"]
        slots = args[10] if len(args) > 10 else kwargs["initial_state_indices"]
        with key_major(state, slots, "rvv_gdn_prefill_reordered_slots"):
            return prefill(*args, **kwargs)

    def decode_fallback(*args, **kwargs):
        state = args[7] if len(args) > 7 else kwargs["initial_state_source"]
        slots = args[8] if len(args) > 8 else kwargs["initial_state_indices"]
        with key_major(state, slots, "rvv_gdn_decode_reordered_slots"):
            return decode(*args, **kwargs)

    with (
        patch.object(ops, "chunk_gated_delta_rule_cpu", prefill_fallback),
        patch.object(
            ops, "fused_sigmoid_gating_delta_rule_update_cpu", decode_fallback
        ),
    ):
        yield activate


def gdn_prefill_checkpoint_dispatch(config):
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    if config.cache_config.mamba_cache_mode != "align":
        raise ValueError("RVV GDN prefill checkpoints require align-mode caching")
    init = QwenGatedDeltaNetAttention.__init__

    @wraps(init)
    def enable(layer, *args, **kwargs):
        init(layer, *args, **kwargs)
        if (
            layer._checkpoint_alignment is not None
            or layer.gqa_interleaved_layout
            or layer.head_k_dim != 128
            or layer.head_v_dim != 128
            or layer.conv_kernel_size != 4
        ):
            raise ValueError("Unsupported model shape for RVV GDN prefill checkpoints")
        layer._checkpoint_alignment = 1

    return patch.object(QwenGatedDeltaNetAttention, "__init__", enable)


def _save_prefill_conv_checkpoints(layer, metadata, raw_qkv):
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    checkpoint = metadata.checkpoint
    assert checkpoint is not None and checkpoint.offsets is not None
    first = metadata.num_decodes
    end = first + metadata.num_prefills
    assert metadata.non_spec_query_start_loc is not None
    assert metadata.non_spec_state_indices_tensor is not None
    offsets = metadata.non_spec_query_start_loc.tolist()
    active_slots = set(metadata.non_spec_state_indices_tensor[:end].tolist())
    destinations = checkpoint.state_indices.tolist()
    conv_state, recurrent_state = layer.kv_cache[:2]
    dim_first = is_conv_state_dim_first()
    state_len = conv_state.shape[-1 if dim_first else -2]

    written = set()
    plan = []
    for row in range(first, end):
        position = checkpoint.offsets[row]
        slot = destinations[row]
        if position == 0 or slot == NULL_BLOCK_ID:
            continue
        if (
            not state_len <= position < offsets[row + 1] - offsets[row]
            or not 0 <= slot < min(conv_state.size(0), recurrent_state.size(0))
            or slot in active_slots
            or slot in written
        ):
            raise RuntimeError("Invalid CPU GDN prefill checkpoint")
        written.add(slot)
        plan.append((row - first, position, slot))

    # Save the raw convolution window. The recurrence saves FP32 state
    # at the same token boundary before processing the suffix.
    for sequence, position, slot in plan:
        stop = offsets[first + sequence] + position
        window = raw_qkv[stop - state_len : stop]
        conv_state[slot].copy_(window.T if dim_first else window)
    return plan


def _run_checkpoint_recurrence(op, args, state, offsets, slots, dimensions, plan):
    # The native kernel accepts cumulative offsets into the full inputs.
    # A call processes adjacent sequences up to the next checkpoint.
    offsets = offsets.clone()
    start = 0
    for sequence, position, destination in plan:
        stop = int(offsets[sequence]) + position
        segment = offsets[start : sequence + 2].clone()
        segment[-1] = stop
        op(
            *args,
            segment.data_ptr(),
            slots[start : sequence + 1].data_ptr(),
            sequence + 1 - start,
            *dimensions,
        )
        state[destination].copy_(state[int(slots[sequence])])
        offsets[sequence] = stop
        start = sequence
    op(
        *args,
        offsets[start:].data_ptr(),
        slots[start:].data_ptr(),
        slots.numel() - start,
        *dimensions,
    )


@contextmanager
def gdn_recurrent_dispatch(
    library: ctypes.CDLL,
    calls: dict[str, int],
    *,
    prefill_checkpoints: bool = False,
    prefill_workspace_tokens: int | None = None,
):
    import vllm._cpu_ops as ops
    from vllm.model_executor.layers.mamba.ops.cpu import gdn_attention

    baseline = ops.chunk_gated_delta_rule_cpu
    core = gdn_attention._cpu_gdn_attention_nonspec
    op = library.rvv_gdn_recurrent_bf16
    op.restype = None
    op.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_long] * 5
    apply_norm = getattr(library, "rvv_gdn_apply_norm", None)
    if apply_norm is not None:
        apply_norm.argtypes = (
            [ctypes.c_void_p] * 2 + [ctypes.c_long] * 2 + [ctypes.c_float]
        )
        apply_norm.restype = None
    square_bf16 = getattr(library, "rvv_gdn_square_bf16", None)
    normalize_bf16 = getattr(library, "rvv_gdn_normalize_bf16", None)
    if square_bf16 is not None and normalize_bf16 is not None:
        square_bf16.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_long] * 3
        square_bf16.restype = None
        normalize_bf16.argtypes = (
            [ctypes.c_void_p] * 3 + [ctypes.c_long] * 3 + [ctypes.c_float]
        )
        normalize_bf16.restype = None
    scratch = local()
    workspace_tokens = prefill_workspace_tokens or (
        2432 if prefill_checkpoints else 2304
    )

    def allocate(name, shape, dtype):
        size = prod(shape)
        buffer = getattr(scratch, name, None)
        if buffer is None or buffer.numel() < size:
            buffer = torch.empty(size, dtype=dtype, device="cpu")
            setattr(scratch, name, buffer)
        return buffer[:size].view(shape)

    def scoped_core(layer, attn_metadata_i, mixed_qkv, b, a, core_attn_out):
        reuse = (
            apply_norm is not None
            and 2048 < attn_metadata_i.num_prefill_tokens <= workspace_tokens
        )
        checkpoints = None
        if prefill_checkpoints and attn_metadata_i.checkpoint is not None:
            checkpoints = _save_prefill_conv_checkpoints(
                layer, attn_metadata_i, mixed_qkv
            )
        previous_checkpoints = (
            getattr(scratch, "checkpoints", None) if prefill_checkpoints else None
        )
        if not reuse and not checkpoints and not previous_checkpoints:
            return core(layer, attn_metadata_i, mixed_qkv, b, a, core_attn_out)
        # The CPU core copies the recurrence result before returning.
        # A nested call or a second invocation gets independent storage.
        previous = getattr(scratch, "available", None)
        scratch.available = reuse and previous is None
        scratch.checkpoints = checkpoints
        try:
            return core(layer, attn_metadata_i, mixed_qkv, b, a, core_attn_out)
        finally:
            scratch.available = previous
            scratch.checkpoints = previous_checkpoints

    def normalize(x, scale, eps, buffer_name=None):
        if (
            buffer_name is not None
            and square_bf16 is not None
            and normalize_bf16 is not None
        ):
            tokens, heads, width = x.shape[-3:]
            stride = x.stride(-3)
            out = allocate(buffer_name, x.shape, torch.float32)
            inverse = allocate("inverse", (*x.shape[:-1], 1), torch.float32)
            # Keep ATen's sum order and reuse the destination for the squares.
            square_bf16(x.data_ptr(), out.data_ptr(), tokens, heads * width, stride)
            torch.sum(out, dim=-1, keepdim=True, out=inverse)
            inverse.add_(eps).rsqrt_()
            normalize_bf16(
                x.data_ptr(),
                inverse.data_ptr(),
                out.data_ptr(),
                tokens,
                heads,
                stride,
                scale,
            )
            return out
        if buffer_name is None:
            x = x.float()
            inverse = x.square().sum(dim=-1, keepdim=True)
        else:
            x = allocate(buffer_name, x.shape, torch.float32).copy_(x)
            squared = allocate("squared", x.shape, torch.float32)
            torch.square(x, out=squared)
            inverse = allocate("inverse", (*x.shape[:-1], 1), torch.float32)
            torch.sum(squared, dim=-1, keepdim=True, out=inverse)
        inverse.add_(eps).rsqrt_()
        if (
            apply_norm is not None
            and x.device.type == "cpu"
            and x.size(-3) >= 512
            and x.is_contiguous()
        ):
            # Q/K start as BF16, so x.float() supplies private scratch storage.
            apply_norm(
                x.data_ptr(), inverse.data_ptr(), inverse.numel(), x.size(-1), scale
            )
            return x
        return (x * inverse * scale).to(torch.bfloat16).float().contiguous()

    def forward(
        query,
        key,
        value,
        g,
        beta,
        initial_state,
        output_final_state,
        cu_seqlens,
        head_first,
        use_qk_l2norm_in_kernel,
        initial_state_indices,
        eps=1e-5,
    ):
        checkpoints = (
            getattr(scratch, "checkpoints", None) if prefill_checkpoints else None
        )
        sequences = initial_state_indices.numel()
        width = query.size(-1)
        heads = query.size(-2)
        value_heads = value.size(-2)
        if (
            head_first
            or not output_final_state
            or not use_qk_l2norm_in_kernel
            or query.size(0) != 1
            or width != 128
            or key.shape != query.shape
            or value.shape[:2] != query.shape[:2]
            or value.size(-1) != width
            or value_heads % heads != 0
            or g.shape != value.shape[:-1]
            or beta.shape != g.shape
            or cu_seqlens.numel() != sequences + 1
            or initial_state.dtype != torch.float32
            or initial_state.shape[1:] != (value_heads, width, width)
            or initial_state.stride()[1:] != (width * width, width, 1)
            or any(t.dtype != torch.bfloat16 for t in (query, key, value))
            or sequences == 0
            or int(initial_state_indices.min()) < 0
            or int(initial_state_indices.max()) >= initial_state.size(0)
            or (sequences > 1 and initial_state_indices.unique().numel() != sequences)
        ):
            if checkpoints:
                raise RuntimeError("Unsupported recurrence for CPU GDN checkpoint")
            return baseline(
                query,
                key,
                value,
                g,
                beta,
                initial_state,
                output_final_state,
                cu_seqlens,
                head_first,
                use_qk_l2norm_in_kernel,
                initial_state_indices,
                eps,
            )

        reuse = (
            apply_norm is not None
            and getattr(scratch, "available", False)
            and 2048 < query.size(-3) <= workspace_tokens
            and heads == 16
            and value_heads == 32
            and all(
                tensor.device.type == "cpu"
                and tensor.stride(-1) == 1
                and tensor.stride(-2) == width
                and tensor.stride(-3) >= tensor.size(-2) * width
                for tensor in (query, key, value)
            )
        )
        if reuse:
            scratch.available = False
            q = normalize(query, width**-0.5, eps, "query")
            k = normalize(key, 1.0, eps, "key")
            if not value.is_contiguous():
                value = allocate("value", value.shape, value.dtype).copy_(value)
            out = allocate("recurrence_out", value.shape, value.dtype)
            count = "rvv_gdn_prefill_workspace"
            calls[count] = calls.get(count, 0) + 1
        else:
            # ATen keeps the original reduction order for the FP32 norm.
            q = normalize(query, width**-0.5, eps)
            k = normalize(key, 1.0, eps)
            value = value.contiguous()
            out = torch.empty_like(value)
        decay = g.float().exp().contiguous()
        beta = beta.float().contiguous()
        offsets = cu_seqlens.to(torch.int32).contiguous()
        slots = initial_state_indices.to(torch.int32).contiguous()
        calls["rvv_gdn_recurrent"] = calls.get("rvv_gdn_recurrent", 0) + 1
        scope = (
            torch.profiler.record_function("vllm.cpu.rvv_gdn_recurrent")
            if torch.autograd._profiler_enabled()
            else nullcontext()
        )
        args = (
            q.data_ptr(),
            k.data_ptr(),
            value.data_ptr(),
            decay.data_ptr(),
            beta.data_ptr(),
            initial_state.data_ptr(),
            out.data_ptr(),
        )
        dimensions = (heads, value_heads, width, initial_state.stride(0))
        with scope:
            if checkpoints:
                _run_checkpoint_recurrence(
                    op, args, initial_state, offsets, slots, dimensions, checkpoints
                )
                name = "rvv_gdn_internal_checkpoints"
                calls[name] = calls.get(name, 0) + len(checkpoints)
            else:
                op(*args, offsets.data_ptr(), slots.data_ptr(), sequences, *dimensions)
        return out, initial_state

    scope = (
        patch.object(gdn_attention, "_cpu_gdn_attention_nonspec", scoped_core)
        if apply_norm is not None or prefill_checkpoints
        else nullcontext()
    )
    with patch.object(ops, "chunk_gated_delta_rule_cpu", forward), scope:
        yield


def gdn_decode_dispatch(library: ctypes.CDLL, calls: dict[str, int]):
    from vllm.model_executor.layers.mamba.ops.cpu import gdn_attention
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    baseline = gdn_attention._cpu_gdn_attention_nonspec
    op = library.rvv_gdn_decode_bf16
    op.restype = None
    op.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_long] * 5

    def decode(layer, attn_metadata_i, mixed_qkv, b, a, core_attn_out):
        batch = attn_metadata_i.num_decodes
        mixed = attn_metadata_i.num_prefills > 0
        width = layer.head_k_dim
        # Keep the original FP32 state update for a lone decode in a mixed
        # step. V123 reproduced a token change when switching this shape.
        if (
            batch < 1
            or (mixed and batch == 1)
            or attn_metadata_i.num_decode_tokens != batch
            or width != 128
            or layer.head_v_dim != width
            or mixed_qkv.ndim != 2
            or mixed_qkv.size(0) < batch
        ):
            return baseline(layer, attn_metadata_i, mixed_qkv, b, a, core_attn_out)

        slots = attn_metadata_i.non_spec_state_indices_tensor
        conv_state, state = layer.kv_cache[:2]
        heads = layer.num_k_heads // layer.tp_size
        value_heads = layer.num_v_heads // layer.tp_size
        channels = (2 * heads + value_heads) * width
        num_rows = mixed_qkv.size(0)
        if not gdn_attention.is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        if (
            slots is None
            or slots.ndim != 1
            or slots.numel() < batch
            or slots.device.type != "cpu"
            or slots.dtype != torch.int32
            or min(heads, value_heads) < 1
            or value_heads % heads != 0
            or mixed_qkv.shape[-1] != channels
            or a.shape != (num_rows, value_heads)
            or b.shape != a.shape
            or layer.conv1d.weight.shape != (channels, 1, 4)
            or conv_state.shape[1:] != (channels, 3)
            or state.shape[1:] != (value_heads, width, width)
            or state.stride()[1:] != (width * width, width, 1)
            or layer.A_log.shape != (value_heads,)
            or not layer.A_log.is_contiguous()
            or layer.dt_bias.shape != layer.A_log.shape
            or not layer.dt_bias.is_contiguous()
            or core_attn_out.shape != (num_rows, value_heads, width)
            or not core_attn_out.is_contiguous()
            or any(
                t.device.type != "cpu" or t.dtype != torch.float32
                for t in (state, layer.A_log)
            )
            or any(
                t.device.type != "cpu" or t.dtype != torch.bfloat16
                for t in (mixed_qkv, a, b, layer.dt_bias, core_attn_out)
            )
        ):
            return baseline(layer, attn_metadata_i, mixed_qkv, b, a, core_attn_out)

        decode_slots = slots[:batch].contiguous()
        indices = decode_slots.tolist()
        if len(set(indices)) != batch or any(
            index == NULL_BLOCK_ID
            or not 0 <= index < min(state.size(0), conv_state.size(0))
            for index in indices
        ):
            return baseline(layer, attn_metadata_i, mixed_qkv, b, a, core_attn_out)

        if mixed:
            start = attn_metadata_i.non_spec_query_start_loc
            initial = attn_metadata_i.has_initial_state
            end_seq = batch + attn_metadata_i.num_prefills
            end_token = batch + attn_metadata_i.num_prefill_tokens
            if (
                attn_metadata_i.num_spec_decodes
                or attn_metadata_i.spec_sequence_masks is not None
                or attn_metadata_i.num_accepted_tokens is not None
                or start is None
                or initial is None
                or start.ndim != 1
                or initial.ndim != 1
                or slots.numel() < end_seq
                or initial.numel() < end_seq
                or start.numel() <= end_seq
                or end_token != attn_metadata_i.num_actual_tokens
                or end_token > num_rows
                or start[batch].item() != batch
                or start[end_seq].item() != end_token
            ):
                return baseline(layer, attn_metadata_i, mixed_qkv, b, a, core_attn_out)

            prefill_slots = slots[batch:end_seq]
            all_indices = indices + prefill_slots.tolist()
            if len(set(all_indices)) != end_seq or any(
                index == NULL_BLOCK_ID
                or not 0 <= index < min(state.size(0), conv_state.size(0))
                for index in all_indices[batch:]
            ):
                return baseline(layer, attn_metadata_i, mixed_qkv, b, a, core_attn_out)

            # Keep the same decode recurrence in mixed scheduler steps.
            # Pass the following prefill rows to the existing path.
            checkpoint = attn_metadata_i.checkpoint
            if checkpoint is not None:
                assert checkpoint.offsets is not None
                assert checkpoint.query_lens is not None
                assert checkpoint.request_rows is not None
                assert checkpoint.block_cols is not None
                rows = slice(batch, end_seq)
                checkpoint = replace(
                    checkpoint,
                    checkpoint_offsets=checkpoint.checkpoint_offsets[rows],
                    state_indices=checkpoint.state_indices[rows],
                    offsets=checkpoint.offsets[rows],
                    query_lens=checkpoint.query_lens[rows],
                    request_rows=checkpoint.request_rows[rows],
                    block_cols=checkpoint.block_cols[rows],
                )
            prefill = replace(
                attn_metadata_i,
                num_decodes=0,
                num_decode_tokens=0,
                num_actual_tokens=attn_metadata_i.num_prefill_tokens,
                non_spec_query_start_loc=start[batch : end_seq + 1] - batch,
                non_spec_state_indices_tensor=prefill_slots,
                has_initial_state=initial[batch:end_seq],
                checkpoint=checkpoint,
            )

        convolved = gdn_attention.causal_conv1d_update_cpu(
            x=mixed_qkv[:batch].contiguous(),
            conv_state=conv_state,
            weight=layer.conv1d.weight.view(channels, 4),
            bias=layer.conv1d.bias,
            activation=layer.activation,
            conv_state_indices=decode_slots,
        ).contiguous()
        decay_input = a[:batch].contiguous()
        beta_input = b[:batch].contiguous()
        calls["rvv_gdn_decode"] = calls.get("rvv_gdn_decode", 0) + 1
        scope = (
            torch.profiler.record_function("vllm.cpu.rvv_gdn_decode")
            if torch.autograd._profiler_enabled()
            else nullcontext()
        )
        with scope:
            op(
                convolved.data_ptr(),
                decay_input.data_ptr(),
                beta_input.data_ptr(),
                layer.A_log.data_ptr(),
                layer.dt_bias.data_ptr(),
                state.data_ptr(),
                core_attn_out.data_ptr(),
                decode_slots.data_ptr(),
                batch,
                heads,
                value_heads,
                width,
                state.stride(0),
            )

        if mixed:
            calls["rvv_gdn_mixed_decode"] = calls.get("rvv_gdn_mixed_decode", 0) + 1
            return baseline(
                layer,
                prefill,
                mixed_qkv[batch:end_token],
                b[batch:end_token],
                a[batch:end_token],
                core_attn_out[batch:end_token],
            )

    return patch.object(gdn_attention, "_cpu_gdn_attention_nonspec", decode)


@contextmanager
def gdn_layer_dispatch(library: ctypes.CDLL, calls: dict[str, int]):
    """Fuse Qwen3.6 decode and reuse QKVZ output storage during prefill."""
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )
    from vllm.model_executor.layers.mamba.ops.cpu.gdn_attention import (
        is_conv_state_dim_first,
    )
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    baseline = QwenGatedDeltaNetAttention.forward
    qkvz_workspace = local()
    single_op = library.rvv_gdn_layer_bf16
    single_op.restype = ctypes.c_int
    arguments = [ctypes.c_void_p] * 13 + [ctypes.c_long] * 10
    single_op.argtypes = [*arguments, ctypes.c_float]
    batch_op = getattr(library, "rvv_gdn_batch_bf16", None)
    max_batch = small_batch_limit(library)
    if batch_op is not None:
        batch_op.restype = ctypes.c_int
        batch_op.argtypes = [*arguments, ctypes.c_long, ctypes.c_float]
        tile = library.rvv_bf16_tile()
    values = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    silu = torch.nn.functional.silu(values.view(torch.bfloat16).float())

    @cache
    def plan(layer, packed):
        dims = (
            layer.hidden_size,
            layer.num_k_heads,
            layer.num_v_heads,
            layer.head_k_dim,
            layer.head_v_dim,
            layer.tp_size,
        )
        norm = layer.norm
        if (
            dims != (2048, 16, 32, 128, 128, 1)
            or hasattr(layer, "in_proj_qkv")
            or layer.gqa_interleaved_layout
            or layer.conv1d.bias is not None
            or layer.activation not in ("silu", "swish")
            or norm.group_size is not None
            or not norm.norm_before_gate
            or norm.activation not in ("silu", "swish")
            or norm.weight.dtype not in (torch.bfloat16, torch.float32)
        ):
            return None
        projections = (layer.in_proj_qkvz, layer.in_proj_ba, layer.out_proj)
        layout = "rvv_packed" if packed else "rvv_decode"
        kernels = tuple(
            getattr(getattr(proj, "cpu_linear", None), layout, None)
            for proj in projections
        )
        if any(kernel is None for kernel in kernels):
            return None
        qkvz, ba, out = (kernel.weight for kernel in kernels)
        weights = (
            qkvz,
            ba,
            layer.conv1d.weight,
            layer.A_log,
            layer.dt_bias,
            norm.weight,
            out,
        )
        projection_shapes = ((12288, 2048), (64, 2048), (2048, 4096))
        if packed:
            projection_shapes = tuple(
                ((n + tile - 1) // tile, k, tile) for n, k in projection_shapes
            )
        shapes = (
            *projection_shapes[:2],
            (8192, 1, 4),
            (32,),
            (32,),
            (128,),
            projection_shapes[2],
        )
        dtypes = (
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            torch.bfloat16,
            norm.weight.dtype,
            torch.bfloat16,
        )
        if any(
            t.device.type != "cpu"
            or t.shape != s
            or t.dtype != d
            or not t.is_contiguous()
            for t, s, d in zip(weights, shapes, dtypes, strict=True)
        ):
            return None
        return weights, norm.weight.dtype == torch.float32, norm.eps

    def decode_state(layer, batch):
        metadata = get_forward_context().attn_metadata
        meta = metadata.get(layer.prefix) if isinstance(metadata, dict) else None
        # Mixed steps bypass layer fusion. To fuse their decode rows, slice
        # the GDN state indices and CPU attention metadata for the same rows.
        if (
            not isinstance(meta, GDNAttentionMetadata)
            or meta.num_prefills
            or meta.num_spec_decodes
            or meta.num_decodes != batch
            or meta.num_decode_tokens != batch
            or meta.num_actual_tokens != batch
            or meta.spec_sequence_masks is not None
            or meta.num_accepted_tokens is not None
        ):
            return None
        slots = meta.non_spec_state_indices_tensor
        if (
            slots is None
            or slots.shape != (batch,)
            or slots.device.type != "cpu"
            or slots.dtype != torch.int32
            or not slots.is_contiguous()
        ):
            return None

        conv_state, state = layer.kv_cache[:2]
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        conv_strides = conv_state.stride()
        state_strides = state.stride()
        if (
            conv_state.shape[1:] != (8192, 3)
            or conv_strides[1:] not in ((3, 1), (1, 8192))
            or conv_strides[0] < 8192 * 3
            or conv_state.device.type != "cpu"
            or conv_state.dtype != torch.bfloat16
            or state.shape[1:] != (32, 128, 128)
            or state_strides[1:] != (16384, 128, 1)
            or state_strides[0] < 32 * 16384
            or state.device.type != "cpu"
            or state.dtype != torch.float32
        ):
            return None
        return slots, conv_state, state, conv_strides, state_strides[0]

    def forward(layer, hidden_states):
        if (
            hidden_states.ndim != 2
            or hidden_states.size(1) != 2048
            or hidden_states.device.type != "cpu"
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_contiguous()
        ):
            return baseline(layer, hidden_states)
        batch = hidden_states.size(0)
        if batch == 1:
            op, key = single_op, "rvv_gdn_layer"
        elif batch_op is not None and 2 <= batch <= max_batch:
            op, key = batch_op, "rvv_gdn_batch"
        else:
            if batch >= 512:
                projection = getattr(layer, "in_proj_qkvz", None)
                linear = getattr(projection, "cpu_linear", None)
                packed = getattr(linear, "rvv_packed", None)
                if packed is not None:
                    with reuse_prefill_projection_output(packed, qkvz_workspace):
                        return baseline(layer, hidden_states)
            return baseline(layer, hidden_states)
        cache_state = decode_state(layer, batch)
        selected = plan(layer, batch > 1)
        if cache_state is None or selected is None:
            return baseline(layer, hidden_states)
        slots, conv_state, state, conv_strides, state_stride = cache_state

        weights, fp32_norm, epsilon = selected
        output = torch.empty_like(hidden_states)
        buffers = (hidden_states, *weights, silu, conv_state, state, slots, output)
        tail = (batch, epsilon) if batch > 1 else (epsilon,)
        scope = (
            torch.profiler.record_function(f"vllm.cpu.{key}")
            if torch.autograd._profiler_enabled()
            else nullcontext()
        )
        with scope:
            written = op(
                *(tensor.data_ptr() for tensor in buffers),
                2048,
                16,
                32,
                128,
                min(conv_state.size(0), state.size(0)),
                *conv_strides,
                state_stride,
                fp32_norm,
                *tail,
            )
        if not written:
            return baseline(layer, hidden_states)
        calls[key] = calls.get(key, 0) + 1
        return output

    with patch.object(QwenGatedDeltaNetAttention, "forward", forward):
        yield plan, decode_state, silu
