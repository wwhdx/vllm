# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Select the RVV four-tap convolution for compatible GDN states."""

import ctypes
from contextlib import contextmanager, nullcontext
from threading import local
from unittest.mock import patch

import torch
import torch.nn.functional as F


@contextmanager
def gdn_conv_dispatch(
    library: ctypes.CDLL,
    calls: dict[str, int],
    *,
    prefill_checkpoints: bool = False,
    prefill_workspace_tokens: int | None = None,
):
    from vllm.model_executor.layers.mamba.ops.cpu import gdn_attention
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID

    op = library.rvv_gdn_conv_bf16
    op.restype = None
    op.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_long] * 6
    fused_silu = getattr(library, "rvv_gdn_conv_silu_bf16", None)
    strided_silu = None
    silu_table = None
    if fused_silu is not None:
        fused_silu.restype = None
        fused_silu.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_long] * 5
        bits = torch.arange(1 << 16, dtype=torch.int32, device="cpu").to(torch.int16)
        silu_table = F.silu(bits.view(torch.bfloat16))
        strided_silu = getattr(library, "rvv_gdn_conv_silu_strided_bf16", None)
        if strided_silu is not None:
            strided_silu.restype = None
            strided_silu.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_long] * 6
    prefill_default = gdn_attention.causal_conv1d_torch
    decode_default = gdn_attention.causal_conv1d_update_cpu
    core_default = gdn_attention._cpu_gdn_attention_nonspec
    scratch = local()
    workspace_tokens = prefill_workspace_tokens or (
        2432 if prefill_checkpoints else 2304
    )

    def scoped_core(*args, **kwargs):
        depth = getattr(scratch, "depth", 0)
        scratch.depth = depth + 1
        if depth == 0:
            scratch.borrowed = False
        try:
            return core_default(*args, **kwargs)
        finally:
            scratch.depth = depth

    def supported(x, weight, state, bias, slots, sequences, activation, pad_slot):
        if (
            bias is not None
            or x.ndim != 2
            or weight.shape != (x.size(-1), 4)
            or state.ndim != 3
            or state.shape[1:] != (x.size(-1), 3)
            or activation not in (None, False, True, "silu", "swish")
            or any(
                t.device.type != "cpu" or t.dtype != torch.bfloat16
                for t in (x, weight, state)
            )
            or sequences < 1
        ):
            return False
        if slots is None:
            return sequences <= state.size(0) and not 0 <= pad_slot < sequences
        if (
            slots.shape != (sequences,)
            or slots.device.type != "cpu"
            or slots.dtype not in (torch.int32, torch.int64)
        ):
            return False
        indices = slots.tolist()
        return len(set(indices)) == sequences and all(
            0 <= index < state.size(0) and index != pad_slot for index in indices
        )

    def run(x, weight, state, offsets, slots, initial, sequences, activation):
        silu = activation is True or activation in ("silu", "swish")
        strided = (
            strided_silu is not None
            and offsets is not None
            and silu
            and x.size(0) >= 512
            and not x.is_contiguous()
            and x.stride(1) == 1
            and x.stride(0) >= x.size(1)
        )
        if not strided:
            x = x.contiguous()
        weight = weight.contiguous()
        slots = slots.to(torch.int32).contiguous() if slots is not None else None
        offsets = offsets.to(torch.int32).contiguous() if offsets is not None else None
        initial = initial.to(torch.bool).contiguous() if initial is not None else None
        # The torch prefill rounds before SiLU. The native decode update does
        # SiLU on its FP32 accumulator and rounds only the final result.
        fp32_output = offsets is None and silu
        key = "rvv_gdn_conv_decode" if offsets is None else "rvv_gdn_conv_prefill"
        calls[key] = calls.get(key, 0) + 1
        scope = (
            torch.profiler.record_function(f"vllm.cpu.{key}")
            if torch.autograd._profiler_enabled()
            else nullcontext()
        )
        with scope:
            if silu and fused_silu is not None:
                # The core consumes this output before returning. A thread
                # lends one output buffer once per call. At 2304
                # rows, V220 cut 30 strided convolutions from 198 to 97 ms.
                if (
                    strided
                    and getattr(scratch, "depth", 0) == 1
                    and not scratch.borrowed
                    and x.numel() <= workspace_tokens * 8192
                    and int(offsets[0]) == 0
                    and int(offsets[-1]) == x.size(0)
                ):
                    workspace = getattr(scratch, "output", None)
                    if (
                        workspace is None
                        or workspace.size(0) < x.size(0)
                        or workspace.size(1) != x.size(1)
                    ):
                        workspace = torch.empty_like(
                            x, memory_format=torch.contiguous_format
                        )
                        scratch.output = workspace
                    out = workspace[: x.size(0)]
                    scratch.borrowed = True
                else:
                    out = torch.empty_like(x, memory_format=torch.contiguous_format)

                kernel = strided_silu if strided else fused_silu
                dimensions = (sequences, x.size(-1))
                if strided:
                    dimensions += (x.stride(0),)
                kernel(
                    x.data_ptr(),
                    weight.data_ptr(),
                    state.data_ptr(),
                    out.data_ptr(),
                    offsets.data_ptr() if offsets is not None else None,
                    slots.data_ptr() if slots is not None else None,
                    initial.data_ptr() if initial is not None else None,
                    silu_table.data_ptr(),
                    *dimensions,
                    *state.stride(),
                )
                fused_key = f"{key}_silu"
                calls[fused_key] = calls.get(fused_key, 0) + 1
                return out
            out = torch.empty_like(x, dtype=torch.float32 if fp32_output else x.dtype)
            op(
                x.data_ptr(),
                weight.data_ptr(),
                state.data_ptr(),
                out.data_ptr(),
                offsets.data_ptr() if offsets is not None else None,
                slots.data_ptr() if slots is not None else None,
                initial.data_ptr() if initial is not None else None,
                sequences,
                x.size(-1),
                *state.stride(),
                fp32_output,
            )
            return F.silu(out).to(x.dtype) if silu else out

    def prefill(
        x,
        weight,
        bias,
        conv_states,
        query_start_loc,
        cache_indices=None,
        has_initial_state=None,
        activation="silu",
        pad_slot_id=PAD_SLOT_ID,
        **kwargs,
    ):
        sequences = query_start_loc.numel() - 1
        if not supported(
            x.t(),
            weight,
            conv_states,
            bias,
            cache_indices,
            sequences,
            activation,
            pad_slot_id,
        ):
            return prefill_default(
                x.t().contiguous().t() if getattr(scratch, "depth", 0) else x,
                weight,
                bias,
                conv_states,
                query_start_loc,
                cache_indices,
                has_initial_state,
                activation,
                pad_slot_id,
                **kwargs,
            )
        return run(
            x.t(),
            weight,
            conv_states,
            query_start_loc,
            cache_indices,
            has_initial_state,
            sequences,
            activation,
        ).t()

    def decode(
        x,
        conv_state,
        weight,
        bias=None,
        activation=None,
        conv_state_indices=None,
        query_start_loc=None,
        pad_slot_id=None,
        **kwargs,
    ):
        pad = (
            kwargs.get("null_block_id", NULL_BLOCK_ID)
            if pad_slot_id is None
            else pad_slot_id
        )
        if query_start_loc is not None or not supported(
            x,
            weight,
            conv_state,
            bias,
            conv_state_indices,
            x.size(0),
            activation,
            NULL_BLOCK_ID if pad is None else pad,
        ):
            return decode_default(
                x.contiguous() if getattr(scratch, "depth", 0) else x,
                conv_state,
                weight,
                bias,
                activation,
                conv_state_indices,
                query_start_loc,
                pad_slot_id,
                **kwargs,
            )
        return run(
            x, weight, conv_state, None, conv_state_indices, None, x.size(0), activation
        )

    prefill.accepts_strided_qkv = strided_silu is not None
    scope = (
        patch.object(gdn_attention, "_cpu_gdn_attention_nonspec", scoped_core)
        if strided_silu is not None
        else nullcontext()
    )
    with (
        patch.object(gdn_attention, "causal_conv1d_torch", prefill),
        patch.object(gdn_attention, "causal_conv1d_update_cpu", decode),
        scope,
    ):
        yield
