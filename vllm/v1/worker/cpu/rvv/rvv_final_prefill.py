# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reduce Qwen3.6 final-layer prefill work using the requested output rows."""

import ctypes
import itertools
import math
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch

import torch
import torch.nn.modules.module as nn_module

from vllm import _cpu_ops as cpu_ops
from vllm.distributed.kv_transfer import has_kv_transfer_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
from vllm.model_executor.models.qwen3_5 import Qwen3_5Model
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.cpu_attn import (
    CPUAttentionBackend,
    CPUAttentionBackendImpl,
    CPUAttentionMetadata,
)

from .rvv_decoder_backend import patch_final_prefill


def _bf16_key(word):
    bits = word & 0xFFFF
    return 0xFFFF - bits if bits & 0x8000 else bits + 0x8000


def _same_after_final_norm(norm, lower, upper, residual):
    if not (torch.isfinite(lower).all() and torch.isfinite(upper).all()):
        return False
    low_bits, high_bits = lower.view(torch.int16), upper.view(torch.int16)
    different = low_bits != high_bits
    for row in torch.nonzero(different.any(dim=-1)).flatten().tolist():
        res = residual[row]
        # A sufficiently small difference can disappear in the FP32 addition
        # that precedes Gemma RMSNorm, even when the BF16 interval is wide.
        base = res.float()
        if torch.equal(
            (base + lower[row].float()).view(torch.int32),
            (base + upper[row].float()).view(torch.int32),
        ):
            continue
        cols = torch.nonzero(different[row]).flatten()
        ranges = [
            range(_bf16_key(lo), _bf16_key(hi) + 1)
            for lo, hi in zip(low_bits[row, cols].tolist(),
                              high_bits[row, cols].tolist(), strict=True)
        ]
        count = math.prod(len(values) for values in ranges)
        if not 1 <= count <= 8:
            return False
        candidates = lower[row].expand(count, -1).clone()
        candidates.view(torch.int16)[:, cols] = torch.tensor(
            [[-1 - key if key < 0x8000 else key - 0x8000 for key in variant]
             for variant in itertools.product(*ranges)],
            dtype=torch.int16,
        )
        normalized, _ = norm(candidates, res.expand_as(candidates).contiguous())
        if not (normalized.view(torch.int16) == normalized[0].view(torch.int16)).all():
            return False
    return True


def _worth_compacting(metadata, num_scores):
    # Short, wide batches can spend more on both expert paths than they save.
    rows = metadata.num_actual_tokens
    if num_scores <= 4 and rows >= (3072 if num_scores == 1 else 2048):
        return True
    queries = metadata.query_start_loc.diff().long()
    causal_pairs_twice = (queries * (2 * metadata.seq_lens - queries + 1)).sum()
    return int(causal_pairs_twice) >= 8 * 1024**2 * ((num_scores + 3) // 4)


@contextmanager
def final_prefill_dispatch(runner, library, calls, retained_moe=None, bounded_moe=None):
    prepare = getattr(library, "rvv_prepare_attention_prefill_bf16", None)
    model = getattr(runner.model, "language_model", runner.model)
    model = getattr(model, "model", None)
    if (
        prepare is None
        or type(model) is not Qwen3_5Model
        or not runner.is_first_pp_rank
        or not runner.is_last_pp_rank
        or runner.lora_config is not None
        or runner.vllm_config.parallel_config.world_size_across_dp != 1
        or runner.vllm_config.speculative_config is not None
        or model.start_layer != 0
        or not model.layers
        or model.end_layer != len(model.layers)
        or model.aux_hidden_state_layers
        or model.use_sequence_parallel
    ):
        yield
        return

    layer = model.layers[-1]
    if layer.layer_type != "full_attention" or layer.layer_scale:
        yield
        return

    proj = layer.self_attn
    attention = proj.attn
    impl = attention.impl
    rotary = proj.rotary_emb
    packed = getattr(getattr(proj.qkv_proj, "cpu_linear", None), "rvv_packed", None)
    pacc = packed.pacc if packed is not None else None
    if (
        pacc is None
        or pacc.gemm_paired is None
        or (9216, 2048) not in pacc.paired_projections
        or packed.pacc_weight is None
        or packed.pacc_weight.tensor.shape != (9216, 2048)
        or not proj.attn_output_gate
        or (proj.num_heads, proj.num_kv_heads, proj.head_dim) != (16, 2, 256)
        or type(attention) is not Attention
        or attention.attn_backend is not CPUAttentionBackend
        or type(impl) is not CPUAttentionBackendImpl
        or impl.attn_type != AttentionType.DECODER
        or impl.kv_cache_dtype not in ("auto", "bfloat16")
        or attention.kv_sharing_target_layer_name is not None
        or type(proj.q_norm) is not GemmaRMSNorm
        or type(proj.k_norm) is not GemmaRMSNorm
        or type(rotary) is not MRotaryEmbedding
        or rotary.rotary_dim != 64
        or not rotary.is_neox_style
        or rotary.apply_rotary_emb.enable_fp32_compute
    ):
        yield
        return

    # Paired projection packs independent 64-column tiles. K and V are the
    # last 1024 columns, so the existing packed storage can be used in place.
    kv_weight = packed.pacc_weight.tensor[-1024:]
    qkv_weight = packed.pacc_weight.tensor
    prepare.restype = ctypes.c_int
    prepare.argtypes = (
        [ctypes.c_void_p] * 7 + [ctypes.c_long] * 10 + [ctypes.c_float] * 2
    )
    prepare_attn = runner.model_state.prepare_attn
    original = layer.forward
    name = attention.layer_name
    packed_o = getattr(getattr(proj.o_proj, "cpu_linear", None), "rvv_packed", None)
    apply_gate = getattr(library, "rvv_apply_attention_gate_bf16", None)
    supports_unsplit = getattr(torch.ops._C, "cpu_attn_supports_pacc_prefill", None)
    compact_enabled = (
        bounded_moe is not None
        and apply_gate is not None
        and supports_unsplit is not None
        and packed_o is not None
        and packed_o.pacc is pacc
        and (packed_o.n, packed_o.k) == (2048, 4096)
        and packed_o.pacc_weight is not None
        and proj.qkv_proj.bias is None
        and proj.o_proj.bias is None
        and type(layer.input_layernorm) is GemmaRMSNorm
        and type(layer.post_attention_layernorm) is GemmaRMSNorm
        and type(model.norm) is GemmaRMSNorm
        and impl.sliding_window == -1
        and impl.alibi_slopes is None
        and impl.sinks is None
        and not impl.logits_soft_cap
    )
    if compact_enabled:
        apply_gate.restype = None
        apply_gate.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_long] * 5
        bits = torch.arange(65536, dtype=torch.int32).to(torch.int16)
        sigmoid = torch.sigmoid(bits.view(torch.bfloat16))

    def prepare_metadata(batch, *args, **kwargs):
        metadata = prepare_attn(batch, *args, **kwargs)
        if (
            not batch.has_prefill
            or batch.num_tokens < 512
            or batch.has_structured_output_reqs
            or has_kv_transfer_group()
            or not isinstance(metadata, dict)
            or type(metadata.get(name)) is not CPUAttentionMetadata
        ):
            return metadata
        indices = batch.idx_mapping_np
        prompt_scores = runner.prompt_logprobs_worker
        sampler = runner.sampler
        if (
            prompt_scores is None
            or sampler is None
            or prompt_scores.uses_prompt_logprobs[indices].any()
            or any(
                req in getattr(prompt_scores, "token_id_scores", ())
                for req in batch.req_ids
            )
            or getattr(sampler, "return_sampling_mask", False)
            or getattr(sampler, "compute_nans", False)
            or getattr(sampler, "trace_replay_state", None) is not None
        ):
            return metadata
        ready = batch.seq_lens >= torch.as_tensor(batch.prefill_len_np)
        if not ready.all() and (
            sampler.needs_logits_processing[indices].any()
            or sampler.sampling_states.temperature_np[indices].any()
        ):
            return metadata
        if not ready.any():
            # The scheduler discards sampled tokens and their output scores
            # until a request finishes its prompt.
            metadata[name] = replace(metadata[name], rvv_final_kv_only=True)
        elif (
            retained_moe is not None
            and ready.numel() <= 8
            and batch.logits_indices.numel() == ready.numel()
        ):
            requests = (
                ready.nonzero().flatten()
                if compact_enabled and _worth_compacting(metadata[name], int(ready.sum()))
                else None
            )
            rows = batch.logits_indices[ready].to(torch.int64)
            metadata[name] = replace(
                metadata[name], rvv_final_moe_rows=rows, rvv_final_moe_reqs=requests
            )
        return metadata

    def full_forward(hidden, residual, positions, rows, kwargs):
        if rows is None or any(
            module._forward_hooks or module._forward_pre_hooks
            for module in layer.mlp.modules()
        ):
            return original(hidden, residual, positions, **kwargs)
        mlp_forward = layer.mlp.forward

        def forward_mlp(inputs, already_sequence_parallel=False):
            if not already_sequence_parallel:
                result = retained_moe(layer.mlp, inputs, rows)
                if result is not None:
                    for key, count in (
                        ("pacc_final_prefill_moe_calls", 1),
                        ("pacc_final_prefill_moe_rows", rows.numel()),
                    ):
                        calls[key] = calls.get(key, 0) + count
                    return result
            return mlp_forward(inputs, already_sequence_parallel)

        with patch.object(layer.mlp, "forward", forward_mlp):
            return original(hidden, residual, positions, **kwargs)

    def compact_queries(hidden, residual, metadata, rows, qpos, rope, key, value):
        count = rows.numel()
        queries = hidden.new_zeros((64, 2048))
        queries[:count].copy_(hidden.index_select(0, rows))
        raw = hidden.new_empty((64, 9216))
        with pacc.lock:
            packed_input = pacc._packed_input(64, 2048)
            status = pacc.gemm_paired(
                pacc.devices, queries.data_ptr(), qkv_weight.data_ptr(), raw.data_ptr(),
                packed_input.data_ptr(), 64, 2048, 9216,
            )
        if status:
            return None

        query = hidden.new_empty((count, 16, 256))
        small_key = hidden.new_empty((count, 2, 256))
        wq, wk = proj.q_norm.weight, proj.k_norm.weight
        if not prepare(
            *(t.data_ptr() for t in (raw, wq, wk, qpos, rope, query, small_key)),
            count, 16, 2, 256, 64, rope.size(0), qpos.stride(0), 0,
            wq.dtype == torch.float32, wk.dtype == torch.float32,
            proj.q_norm.variance_epsilon, proj.k_norm.variance_epsilon,
        ):
            return None

        requests = metadata.rvv_final_moe_reqs
        seq_lens = metadata.seq_lens.index_select(0, requests)
        starts = torch.arange(count + 1, dtype=torch.int32)
        schedule = cpu_ops.cpu_attn_get_scheduler_metadata(
            num_reqs=count, num_heads=16, num_kv_heads=2, head_dim=256,
            seq_lens=seq_lens, dtype=torch.bfloat16, query_start_loc=starts,
            causal=True, sliding_window_size=-1, isa=attention.isa,
            enable_kv_split=False, kv_cache_dtype=impl.kv_cache_dtype,
        )
        sparse_metadata = replace(
            metadata, num_actual_tokens=count, max_query_len=1,
            query_start_loc=starts, max_seq_len=int(seq_lens.max()), seq_lens=seq_lens,
            block_table=metadata.block_table.index_select(0, requests),
            slot_mapping=metadata.slot_mapping.index_select(0, rows),
            scheduler_metadata=schedule, pacc_prefill_plan=None,
        )
        output = torch.empty_like(query)
        impl.forward(attention, query, key, value, attention.kv_cache, sparse_metadata, output)
        gate = raw[:count, :8192].view(count, 16, 512)[..., 256:]
        apply_gate(
            output.data_ptr(), gate.data_ptr(), sigmoid.data_ptr(), output.data_ptr(),
            count, 16, 256, gate.stride(0), gate.stride(1),
        )

        # Use the same device reduction order as the full output projection.
        padded = hidden.new_zeros((64, 4096))
        padded[:count].copy_(output.flatten(1))
        projected = hidden.new_empty((64, 2048))
        if not pacc.run(padded, packed_o.pacc_weight, projected, 64, 4096, 2048):
            return None
        inputs, selected_residual = layer.post_attention_layernorm(
            projected[:count], residual.index_select(0, rows)
        )
        bounds = bounded_moe(layer.mlp, inputs)
        if bounds is None or not _same_after_final_norm(model.norm, *bounds, selected_residual):
            return None
        return hidden.index_copy_(0, rows, bounds[0]), residual.index_copy_(
            0, rows, selected_residual
        )

    def forward(hidden_states, residual, positions, **kwargs):
        if (
            not is_forward_context_available()
            or layer._forward_hooks
            or layer._forward_pre_hooks
            or attention._forward_hooks
            or attention._forward_pre_hooks
            or nn_module._global_forward_hooks
            or nn_module._global_forward_pre_hooks
            or torch.compiler.is_compiling()
        ):
            return original(hidden_states, residual, positions, **kwargs)
        ctx = get_forward_context()
        metadata = (
            ctx.attn_metadata.get(name) if isinstance(ctx.attn_metadata, dict) else None
        )
        rows = hidden_states.size(0)
        if type(metadata) is not CPUAttentionMetadata or metadata.num_actual_tokens != rows:
            return original(hidden_states, residual, positions, **kwargs)
        moe_rows = metadata.rvv_final_moe_rows
        requests = metadata.rvv_final_moe_reqs
        compact = (
            compact_enabled
            and requests is not None
            and moe_rows is not None
            and metadata.causal
            and metadata.dynamic_causal is None
            and metadata.scheduler_metadata is not None
            and not metadata.use_sdpa_prefill
            and pacc.supports_rows(rows, 9216, 2048)
            and pacc.supports_rows(rows, 2048, 4096)
            and supports_unsplit(metadata.scheduler_metadata)
            and torch.equal(metadata.query_start_loc[requests + 1] - 1, moe_rows)
            and not any(
                module._forward_hooks or module._forward_pre_hooks
                for module in layer.modules()
            )
            and not model.norm._forward_hooks
            and not model.norm._forward_pre_hooks
        )
        slots = (
            ctx.slot_mapping.get(name) if isinstance(ctx.slot_mapping, dict) else None
        )
        if (
            (not compact and not metadata.rvv_final_kv_only)
            or slots is None
            or hidden_states.shape != (rows, 2048)
            or hidden_states.dtype != torch.bfloat16
            or residual is None
            or positions.shape not in ((rows,), (3, rows))
            or positions.dtype != torch.int64
        ):
            return full_forward(hidden_states, residual, positions, moe_rows, kwargs)

        rope = rotary._match_cos_sin_cache_dtype(hidden_states)
        wk = proj.k_norm.weight
        text_pos = positions if positions.ndim == 1 else positions[0]
        if (
            not rope.is_contiguous()
            or rope.dtype != torch.bfloat16
            or rope.shape[1:] != (64,)
            or not wk.is_contiguous()
            or wk.dtype not in (torch.float32, torch.bfloat16)
            or (compact and (
                not proj.q_norm.weight.is_contiguous()
                or proj.q_norm.weight.dtype not in (torch.float32, torch.bfloat16)
            ))
            or (
                positions.ndim == 2
                and not (
                    torch.equal(text_pos, positions[1])
                    and torch.equal(text_pos, positions[2])
                )
            )
            or (text_pos < 0).any()
            or (text_pos >= rope.size(0)).any()
        ):
            return full_forward(hidden_states, residual, positions, moe_rows, kwargs)

        hidden, updated_residual = layer.input_layernorm(hidden_states, residual)
        raw = hidden.new_empty((rows, 1024))
        with pacc.lock:
            packed_input = pacc._packed_input(rows, 2048)
            status = pacc.gemm_paired(
                pacc.devices,
                hidden.data_ptr(),
                kv_weight.data_ptr(),
                raw.data_ptr(),
                packed_input.data_ptr(),
                rows,
                2048,
                1024,
            )
        if status:
            raise RuntimeError(f"PACC final-layer KV projection failed ({status})")

        key = raw.new_empty((rows, 2, 256))
        if not prepare(
            raw.data_ptr(), None, wk.data_ptr(), text_pos.data_ptr(), rope.data_ptr(),
            None, key.data_ptr(), rows, 0, 2, 256, 64, rope.size(0), text_pos.stride(0),
            0, False, wk.dtype == torch.float32, 0.0, proj.k_norm.variance_epsilon
        ):
            raise RuntimeError("PACC final-layer KV normalization failed")
        value = raw[:, 512:].view(rows, 2, 256)
        impl.do_kv_cache_update(attention, key, value, attention.kv_cache, slots)
        if compact:
            result = compact_queries(
                hidden, updated_residual, metadata, moe_rows,
                text_pos.index_select(0, moe_rows), rope, key, value,
            )
            if result is None:
                calls["pacc_final_prefill_query_fallbacks"] = (
                    calls.get("pacc_final_prefill_query_fallbacks", 0) + 1
                )
                return full_forward(hidden_states, residual, positions, moe_rows, kwargs)
            for counter, increment in (
                ("pacc_final_prefill_query_calls", 1),
                ("pacc_final_prefill_query_rows", moe_rows.numel()),
            ):
                calls[counter] = calls.get(counter, 0) + increment
            return result
        calls["pacc_final_prefill_kv_calls"] = (
            calls.get("pacc_final_prefill_kv_calls", 0) + 1
        )
        calls["pacc_final_prefill_kv_rows"] = (
            calls.get("pacc_final_prefill_kv_rows", 0) + rows
        )
        return hidden, updated_residual

    with (
        patch.object(runner.model_state, "prepare_attn", prepare_metadata),
        patch_final_prefill(layer, forward),
    ):
        yield
