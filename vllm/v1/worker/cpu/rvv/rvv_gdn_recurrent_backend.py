# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Run a cache-resident GDN recurrence for compatible BF16 prefills."""

import contextlib
import ctypes
import os
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import cache, wraps
from itertools import accumulate
from math import prod
from threading import local
from unittest.mock import patch

import torch

from .rvv_linear_backend import (
    normalize_gdn_output_inplace,
    reuse_prefill_projection_output,
    small_batch_limit,
)


def bind_gdn_state_batch_copy(library: ctypes.CDLL, calls: dict[str, int]):
    native = getattr(library, "rvv_gdn_copy_state_batch", None)
    if native is None:
        return None

    class StateCopy(ctypes.Structure):
        _fields_ = [
            ("dest", ctypes.c_void_p),
            ("src", ctypes.c_void_p),
            ("bytes", ctypes.c_size_t),
        ]

    native.argtypes = [ctypes.POINTER(StateCopy), ctypes.c_long]
    native.restype = ctypes.c_int

    def copy_batch(copies):
        spans = (StateCopy * len(copies))(*copies)
        if not native(spans, len(spans)):
            return False
        key = "rvv_gdn_state_batch_copy"
        calls[key] = calls.get(key, 0) + 1
        key = "rvv_gdn_state_batch_copy_bytes"
        calls[key] = calls.get(key, 0) + sum(size for _, _, size in copies)
        return True

    return copy_batch


def bind_gdn_decode_pair_slots(library: ctypes.CDLL, calls: dict[str, int]):
    """Bind the two-position GDN kernel that stores both rollback slots.

    The incoming slots receive the state after the second position while
    ``first_slots`` receive the state after the first position.  Callers keep
    the request's active slot in column zero of the block table and swap the
    two columns after a rejected draft.
    """
    native = getattr(library, "rvv_gdn_decode_pair_slots_bf16", None)
    if native is None:
        return None
    native.restype = ctypes.c_int
    native.argtypes = (
        [ctypes.c_void_p] * 13
        + [ctypes.c_long] * 11
        + [ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p]
    )

    def run(*args):
        written = native(*args)
        if written:
            calls["rvv_gdn_decode_pair_slots"] = (
                calls.get("rvv_gdn_decode_pair_slots", 0) + 1
            )
        return written

    return run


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
    speculative = config.speculative_config
    mtp_ok = speculative is None or (
        speculative.method == "mtp"
        and speculative.num_speculative_tokens == 1
        and not getattr(
            getattr(config, "scheduler_config", None), "async_scheduling", False
        )
    )
    if (
        text.model_type != "qwen3_5_moe_text"
        or model.dtype != torch.bfloat16
        or state_dtype != torch.float32
        or getattr(text, "linear_key_head_dim", None) != 128
        or getattr(text, "linear_value_head_dim", None) != 128
        or getattr(text, "linear_num_value_heads", None) != 32
        or config.parallel_config.world_size != 1
        or not mtp_ok
        or config.kv_transfer_config is not None
    ):
        raise ValueError(
            "RVV_GDN_BLOCKED_STATE requires single-worker Qwen3.6 BF16 with "
            "32 FP32 recurrent heads of width 128, without KV transfer; only "
            "MTP with num_speculative_tokens=1 is allowed for speculation"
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
    spec_decode = getattr(ops, "fused_sigmoid_gating_delta_rule_update_spec_cpu", None)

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

    def spec_decode_fallback(*args, **kwargs):
        assert spec_decode is not None
        state = args[7] if len(args) > 7 else kwargs["initial_state_source"]
        slots = args[8] if len(args) > 8 else kwargs["spec_state_indices"]
        if slots.ndim == 2:
            slots = slots.reshape(-1)
        with key_major(state, slots, "rvv_gdn_spec_reordered_slots"):
            return spec_decode(*args, **kwargs)

    patches = [
        patch.object(ops, "chunk_gated_delta_rule_cpu", prefill_fallback),
        patch.object(
            ops, "fused_sigmoid_gating_delta_rule_update_cpu", decode_fallback
        ),
    ]
    if spec_decode is not None:
        patches.append(
            patch.object(
                ops,
                "fused_sigmoid_gating_delta_rule_update_spec_cpu",
                spec_decode_fallback,
            )
        )
    with contextlib.ExitStack() as stack:
        for item in patches:
            stack.enter_context(item)
        yield activate


def gdn_prefill_checkpoint_dispatch(config):
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    if config.cache_config.mamba_cache_mode != "align":
        raise ValueError("RVV GDN prefill checkpoints require align-mode caching")
    supports_junction = (
        os.environ.get("RVV_GDN_JUNCTION_CHECKPOINT") == "1"
        and not config.scheduler_config.async_scheduling
        and config.speculative_config is None
        and config.kv_transfer_config is None
        and config.ec_transfer_config is None
    )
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
        if supports_junction:
            layer._prefill_checkpoint_blocks = 2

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
    snapshots = [(checkpoint.offsets, checkpoint.state_indices.tolist())]
    if checkpoint.earlier is not None:
        assert checkpoint.earlier.offsets is not None
        snapshots.insert(
            0, (checkpoint.earlier.offsets, checkpoint.earlier.state_indices.tolist())
        )
    conv_state, recurrent_state = layer.kv_cache[:2]
    dim_first = is_conv_state_dim_first()
    state_len = conv_state.shape[-1 if dim_first else -2]

    written = set()
    plan = []
    for row in range(first, end):
        for positions, destinations in snapshots:
            position, slot = positions[row], destinations[row]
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
    query_offsets = offsets
    offsets = query_offsets.clone()
    start = 0
    for sequence, position, destination in plan:
        stop = int(query_offsets[sequence]) + position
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


def _run_native_checkpoints(op, args, offsets, slots, dimensions, plan):
    sequences = slots.numel()
    starts = offsets.tolist()
    counts = [0] * (sequences + 1)
    records: list[int] = []
    for sequence, position, slot in plan:
        counts[sequence + 1] += 1
        records.extend((starts[sequence] + position, slot))
    ranges = (ctypes.c_int32 * len(counts))(*accumulate(counts))
    checkpoints = (ctypes.c_int32 * len(records))(*records)
    return op(
        *args,
        offsets.data_ptr(),
        slots.data_ptr(),
        ctypes.addressof(ranges),
        ctypes.addressof(checkpoints),
        sequences,
        *dimensions,
    )


@contextmanager
def gdn_recurrent_dispatch(
    library: ctypes.CDLL,
    calls: dict[str, int],
    *,
    prefill_checkpoints: bool = False,
    prefill_workspace_tokens: int | None = None,
    pacc=None,
):
    import vllm._cpu_ops as ops
    from vllm.model_executor.layers.mamba.ops.cpu import gdn_attention

    baseline = ops.chunk_gated_delta_rule_cpu
    core = gdn_attention._cpu_gdn_attention_nonspec
    strided_op = getattr(library, "rvv_gdn_recurrent_strided_bf16", None)
    packed_tail = strided_tail = None
    if pacc is not None:
        if pacc.gdn_recurrent is not None:
            packed_tail = getattr(library, "rvv_gdn_recurrent_tail_bf16", None)
        if pacc.gdn_recurrent_strided is not None:
            strided_tail = getattr(library, "rvv_gdn_recurrent_tail_strided_bf16", None)
    # Keep the PACC route when only the packed entry points are available.
    if strided_op is not None and (packed_tail is None or strided_tail is not None):
        op = strided_op
        use_strided = True
    else:
        op = library.rvv_gdn_recurrent_bf16
        use_strided = False
    op.restype = None
    op.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_long] * (6 if use_strided else 5)
    run_recurrent: Callable[..., None] = op
    run_checkpoints = None
    if prefill_checkpoints and use_strided:
        run_checkpoints = getattr(
            library, "rvv_gdn_recurrent_checkpoints_strided_bf16", None
        )
        if run_checkpoints is not None:
            run_checkpoints.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_long] * 6
            run_checkpoints.restype = ctypes.c_int
    host_tail = strided_tail if use_strided else packed_tail
    if host_tail is not None:
        blocked = getattr(library, "rvv_gdn_state_uses_blocks", None)
        if blocked is not None:
            host_tail_pointer = ctypes.cast(host_tail, ctypes.c_void_p)
            blocked.argtypes = [ctypes.c_long] * 2
            blocked.restype = ctypes.c_bool

            def hybrid_recurrent(*args):
                heads, value_heads, width = args[10:13]
                if (
                    (heads, value_heads, width) == (16, 32, 128)
                    and blocked(width, 16)
                    and pacc.run_gdn_recurrent(
                        host_tail_pointer, *args[:10], *args[13:], strided=use_strided
                    )
                ):
                    return
                op(*args)

            run_recurrent = hybrid_recurrent
            # Keep the segmented hybrid path when only one library has the new ABI.
            run_checkpoints = None
            checkpoint_tail = getattr(
                library, "rvv_gdn_recurrent_checkpoints_tail_strided_bf16", None
            )
            if (
                prefill_checkpoints
                and use_strided
                and checkpoint_tail is not None
                and getattr(pacc, "gdn_recurrent_checkpoints", None) is not None
            ):
                checkpoint_host = ctypes.cast(checkpoint_tail, ctypes.c_void_p)

                def hybrid_checkpoints(*args):
                    heads, value_heads, width = args[12:15]
                    return (
                        (heads, value_heads, width) == (16, 32, 128)
                        and blocked(width, 16)
                        and pacc.run_gdn_recurrent(
                            checkpoint_host, *args[:12], *args[15:], checkpoints=True
                        )
                    )

                run_checkpoints = hybrid_checkpoints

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
    prepare_prefill = getattr(library, "rvv_gdn_prepare_prefill_bf16", None)
    if prepare_prefill is not None and library.rvv_bf16_tile() != 16:
        prepare_prefill = None
    if prepare_prefill is not None:
        prepare_prefill.argtypes = (
            [ctypes.c_void_p] * 6 + [ctypes.c_long] * 6 + [ctypes.c_float] * 2
        )
        prepare_prefill.restype = None
    scratch = local()
    workspace_tokens = prefill_workspace_tokens or (
        2432 if prefill_checkpoints else 2304
    )
    min_workspace_tokens = 2048

    def use_workspace(tokens):
        return 0 < tokens <= workspace_tokens and (
            prepare_prefill is not None
            or (apply_norm is not None and tokens >= min_workspace_tokens)
        )

    def allocate(name, shape, dtype):
        size = prod(shape)
        buffer = getattr(scratch, name, None)
        if buffer is None or buffer.numel() < size:
            buffer = torch.empty(size, dtype=dtype, device="cpu")
            setattr(scratch, name, buffer)
        return buffer[:size].view(shape)

    def scoped_core(layer, attn_metadata_i, mixed_qkv, b, a, core_attn_out):
        reuse = use_workspace(attn_metadata_i.num_prefill_tokens)
        checkpoints = None
        if prefill_checkpoints and attn_metadata_i.checkpoint is not None:
            checkpoints = _save_prefill_conv_checkpoints(
                layer, attn_metadata_i, mixed_qkv
            )
        previous_checkpoints = (
            getattr(scratch, "checkpoints", None) if prefill_checkpoints else None
        )
        previous = getattr(scratch, "available", None)
        previous_output = getattr(scratch, "output", None)
        direct_output = previous is None and attn_metadata_i.num_prefill_tokens >= 512
        if not (
            reuse
            or checkpoints
            or previous_checkpoints
            or direct_output
            or previous_output is not None
        ):
            return core(layer, attn_metadata_i, mixed_qkv, b, a, core_attn_out)
        # The recurrence can write into the CPU core's prefill slice. A nested
        # call or a second invocation gets independent storage.
        output = None
        if direct_output:
            start = attn_metadata_i.num_decode_tokens
            stop = start + attn_metadata_i.num_prefill_tokens
            output = core_attn_out[start:stop].unsqueeze(0)
        scratch.available = reuse and previous is None
        scratch.checkpoints = checkpoints
        scratch.output = output
        try:
            return core(layer, attn_metadata_i, mixed_qkv, b, a, core_attn_out)
        finally:
            scratch.available = previous
            scratch.checkpoints = previous_checkpoints
            scratch.output = previous_output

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

        tokens = query.size(-3)
        reuse = (
            getattr(scratch, "available", False)
            and use_workspace(tokens)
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
        out = getattr(scratch, "output", None)
        if out is not None:
            scratch.output = None
            if (
                out.shape != value.shape
                or out.device != value.device
                or out.dtype != value.dtype
                or not out.is_contiguous()
            ):
                out = None
        if reuse:
            scratch.available = False
            value_ready = use_strided or value.is_contiguous()
            if prepare_prefill is None:
                q = normalize(query, width**-0.5, eps, "query")
                k = normalize(key, 1.0, eps, "key")
                if not value_ready:
                    value = allocate("value", value.shape, value.dtype).copy_(value)
            else:
                q = allocate("query", query.shape, torch.float32)
                k = allocate("key", key.shape, torch.float32)
                packed = (
                    value
                    if value_ready
                    else allocate("value", value.shape, value.dtype)
                )
                prepare_prefill(
                    query.data_ptr(),
                    key.data_ptr(),
                    value.data_ptr(),
                    q.data_ptr(),
                    k.data_ptr(),
                    packed.data_ptr() if packed is not value else None,
                    tokens,
                    heads,
                    value_heads,
                    query.stride(-3),
                    key.stride(-3),
                    value.stride(-3),
                    eps,
                    width**-0.5,
                )
                value = packed
                count = "rvv_gdn_prefill_prepare"
                calls[count] = calls.get(count, 0) + 1
            if out is None:
                out = allocate("recurrence_out", value.shape, value.dtype)
            count = "rvv_gdn_prefill_workspace"
            calls[count] = calls.get(count, 0) + 1
        else:
            # ATen keeps the original reduction order for the FP32 norm.
            q = normalize(query, width**-0.5, eps)
            k = normalize(key, 1.0, eps)
            value = value.contiguous()
            if out is None:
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
        dimensions: tuple[int, ...] = (
            heads,
            value_heads,
            width,
            initial_state.stride(0),
        )
        if use_strided:
            dimensions += (value.stride(-3),)
        with scope:
            if checkpoints:
                if run_checkpoints is not None and _run_native_checkpoints(
                    run_checkpoints, args, offsets, slots, dimensions, checkpoints
                ):
                    native = "rvv_gdn_native_checkpoint_recurrent"
                    calls[native] = calls.get(native, 0) + 1
                else:
                    _run_checkpoint_recurrence(
                        run_recurrent,
                        args,
                        initial_state,
                        offsets,
                        slots,
                        dimensions,
                        checkpoints,
                    )
                name = "rvv_gdn_internal_checkpoints"
                calls[name] = calls.get(name, 0) + len(checkpoints)
            else:
                run_recurrent(
                    *args, offsets.data_ptr(), slots.data_ptr(), sequences, *dimensions
                )
        return out, initial_state

    scope = (
        patch.object(gdn_attention, "_cpu_gdn_attention_nonspec", scoped_core)
        if prepare_prefill is not None or apply_norm is not None or prefill_checkpoints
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
                checkpoint = checkpoint.slice_rows(slice(batch, end_seq))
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
def gdn_layer_dispatch(
    library: ctypes.CDLL,
    calls: dict[str, int],
    *,
    pair_projections: dict[tuple[torch.nn.Module, bool], int] | None = None,
):
    """Fuse Qwen3.6 decode and reuse GDN output storage during prefill."""
    from vllm.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )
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
    pair_slots_op = bind_gdn_decode_pair_slots(library, calls)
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
        qkvz_kernel, ba_kernel, out_kernel = tuple(
            getattr(getattr(proj, "cpu_linear", None), layout, None)
            for proj in projections
        )
        if qkvz_kernel is None or ba_kernel is None or out_kernel is None:
            return None
        weights = (
            qkvz_kernel.weight,
            ba_kernel.weight,
            layer.conv1d.weight,
            layer.A_log,
            layer.dt_bias,
            norm.weight,
            out_kernel.weight,
        )
        projection_shapes: tuple[tuple[int, ...], ...] = (
            (12288, 2048),
            (64, 2048),
            (2048, 4096),
        )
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

    def verification_slots(context, meta, batch):
        if (
            not isinstance(meta, GDNAttentionMetadata)
            or not meta.spec_uses_fixed_slots
            or is_conv_state_dim_first()
            or meta.num_prefills
            or meta.num_decodes
            or not 1 <= meta.num_spec_decodes <= 8
            or meta.num_spec_decode_tokens != batch
            or batch != 2 * meta.num_spec_decodes
            or meta.spec_state_indices_tensor is None
            or meta.spec_state_indices_tensor.ndim != 2
            or meta.spec_state_indices_tensor.shape[1] < 2
            or meta.uniform_spec_sequence_length not in (None, 2)
        ):
            return None
        slot_tables = context.additional_kwargs.setdefault(
            "rvv_gdn_verification_slots", {}
        )
        key = id(meta)
        if key not in slot_tables:
            requests = meta.num_spec_decodes
            indices = meta.spec_state_indices_tensor[:requests, :2]
            slot_tables[key] = (
                indices.to(torch.int32).T.contiguous()
                if indices.device.type == "cpu"
                and indices.shape[0] == requests
                and not bool((indices < 0).any())
                else None
            )
        return slot_tables[key]

    def decode_state(layer, batch, *, verify=False):
        context = get_forward_context()
        metadata = context.attn_metadata
        meta = metadata.get(layer.prefix) if isinstance(metadata, dict) else None
        if verify:
            slots = verification_slots(context, meta, batch)
            if slots is None:
                return None
        elif (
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
        else:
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
            conv_state.shape[1] != 8192
            or conv_state.shape[2] < 3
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

    def prefill_core_output(layer, hidden_states):
        metadata = get_forward_context().attn_metadata
        meta = metadata.get(layer.prefix) if isinstance(metadata, dict) else None
        batch = hidden_states.size(0)
        if (
            layer._forward_method != layer.forward_cpu
            or not isinstance(meta, GDNAttentionMetadata)
            or meta.spec_sequence_masks is not None
            or meta.num_accepted_tokens is not None
            or meta.num_prefills == 0
            or meta.num_actual_tokens != batch
            or meta.num_prefill_tokens + meta.num_decode_tokens != batch
        ):
            return None
        state_len = layer.kv_cache[0].size(-1 if is_conv_state_dim_first() else -2)
        if state_len != layer.conv1d.weight.size(-1) - 1:
            return None
        # The non-speculative CPU core writes both token ranges in full. The
        # synchronous output projection consumes this buffer before it is reused.
        dims = (layer.num_v_heads // layer.tp_size, layer.head_v_dim)
        output = getattr(qkvz_workspace, "core_output", None)
        if output is None or output.size(0) < batch or output.shape[1:] != dims:
            output = hidden_states.new_empty((batch, *dims))
            qkvz_workspace.core_output = output
        return output[:batch]

    def pair_uniform_spec(layer, hidden_states):
        if pair_slots_op is None or not is_forward_context_available():
            return None
        batch = hidden_states.size(0)
        if not 2 <= batch <= 16 or batch % 2:
            return None
        cache_state = decode_state(layer, batch, verify=True)
        if cache_state is None:
            return None
        state_indices, conv_state, state, conv_strides, state_stride = cache_state
        requests = batch // 2
        slots, first_slots = state_indices.unbind()
        # A single pair uses row-major GEMV. Multiple pairs share the packed
        # weight tiles used by batched decode.
        packed = requests > 1
        selected = plan(layer, packed)
        if selected is None:
            return None
        projections = (
            pair_projections.get((layer, packed))
            if pair_projections is not None
            else None
        )
        weights, fp32_norm, epsilon = selected
        # The native pair kernel interleaves positions across requests:
        # rows [0, requests) hold position zero, rows [requests, 2 * requests)
        # hold position one.  Convert from the request-major model batch.
        paired = hidden_states
        if packed:
            paired = (
                hidden_states.view(requests, 2, 2048)
                .transpose(0, 1)
                .reshape(batch, 2048)
            )
        output = torch.empty_like(hidden_states)
        scope = (
            torch.profiler.record_function("vllm.cpu.rvv_gdn_decode_pair_slots")
            if torch.autograd._profiler_enabled()
            else nullcontext()
        )
        with scope:
            written = pair_slots_op(
                paired.data_ptr(),
                *(tensor.data_ptr() for tensor in weights),
                silu.data_ptr(),
                conv_state.data_ptr(),
                state.data_ptr(),
                slots.data_ptr(),
                output.data_ptr(),
                2048,
                16,
                32,
                128,
                min(conv_state.size(0), state.size(0)),
                *conv_strides,
                state_stride,
                fp32_norm,
                requests,
                epsilon,
                projections,
                first_slots.data_ptr(),
            )
        if not written:
            return None
        if packed:
            return output.view(2, requests, 2048).transpose(0, 1).reshape(batch, 2048)
        return output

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
        paired = pair_uniform_spec(layer, hidden_states)
        if paired is not None:
            return paired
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
                    with reuse_prefill_projection_output(
                        packed, qkvz_workspace
                    ) as owns_workspace:
                        if owns_workspace:
                            core_output = prefill_core_output(layer, hidden_states)
                            if core_output is not None:
                                key = "rvv_gdn_prefill_core_workspace"
                                calls[key] = calls.get(key, 0) + 1
                                with normalize_gdn_output_inplace(core_output):
                                    return layer.forward_cpu(
                                        hidden_states, core_attn_out=core_output
                                    )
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
