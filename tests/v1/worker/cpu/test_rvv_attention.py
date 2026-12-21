# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Eligibility and single-write contract of eager QKVG attention adapters."""

from dataclasses import replace

import pytest
import torch
from transformers import LlamaConfig

from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.forward_context import create_forward_context, override_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.cpu_attn import (
    CPUAttentionBackend,
    CPUAttentionMetadata,
)
from vllm.v1.worker.cpu.rvv.rvv_attention import RVVQKVGAttention


@pytest.fixture(scope="module")
def config(tmp_path_factory):
    path = tmp_path_factory.mktemp("rvv_attention")
    LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(path)
    return VllmConfig(
        model_config=ModelConfig(model=str(path), dtype="bfloat16", enforce_eager=True)
    )


@pytest.fixture
def layer(config, request):
    with set_current_vllm_config(config), set_default_torch_dtype(torch.bfloat16):
        attention = Attention(
            16,
            256,
            1 / 16,
            num_kv_heads=2,
            prefix=request.node.name,
            attn_backend=CPUAttentionBackend,
        )
    attention.isa = "rvv"
    attention.kv_cache = torch.zeros((2, 2, 32, 512), dtype=torch.bfloat16)
    return attention


def step(config, layer, page=0):
    name = layer.layer_name
    slots = torch.tensor([page * 32])
    metadata = CPUAttentionMetadata(
        num_actual_tokens=1,
        max_query_len=1,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        max_seq_len=1,
        seq_lens=torch.ones(1, dtype=torch.int32),
        block_table=torch.tensor([[page]], dtype=torch.int32),
        slot_mapping=slots,
        scheduler_metadata=torch.zeros(192, dtype=torch.int8),
    )
    return create_forward_context({name: metadata}, config, slot_mapping={name: slots})


def single_token(
    qkvg, cache, out, slots, starts, lengths, table, scheduler, scale, tiled=False
):
    # One token attends only to its own value, repeated across grouped heads.
    if tiled or qkvg.stride(1) != 1:
        return False
    k, v = qkvg[0, 4096:5120].view(2, 2, 256)
    page = slots[0] // 32
    kv = cache.view(2, 2, 2, 32, 256)
    kv[page, :, 0, 0] += k
    kv[page, :, 1, 0] += v
    out.view(2, 8, 256).copy_(kv[table[0, 0], :, 1, 0].unsqueeze(1))
    return True


def test_packed_uses_current_slots_metadata_and_cache(config, layer):
    calls: dict[str, int] = {}
    ops = RVVQKVGAttention(calls, single_token)
    rows = torch.ones(1, 9216, dtype=torch.bfloat16)
    output = torch.zeros(1, 4096, dtype=rows.dtype)
    for page in (0, 1):
        layer.kv_cache = torch.zeros_like(layer.kv_cache)
        rows.fill_(page + 1)
        with override_forward_context(step(config, layer, page)):
            binding = ops.resolve(layer, ops.current(), 1)
            assert binding is not None
            assert ops.decode(layer, rows, binding, output)
        assert output.eq(page + 1).all()
        assert not layer.kv_cache[1 - page].any()
    assert calls["rvv_full_attn_packed_decode"] == 2


@pytest.mark.parametrize("tiled", [False, True])
def test_rejection_preserves_kv_and_output(config, layer, tiled):
    ops = RVVQKVGAttention({}, single_token)
    layer.impl.tiled_kv = tiled
    rows = (
        torch.ones(1, 9216, dtype=torch.bfloat16)
        if tiled
        else torch.ones(1, 18432, dtype=torch.bfloat16)[:, ::2]
    )
    output = torch.full((1, 4096), -1, dtype=rows.dtype)
    context = step(config, layer)
    binding = ops.resolve(layer, ops.current(context), 1, mode="packed")
    assert binding is not None
    assert not ops.decode(layer, rows, binding, output)
    assert output.eq(-1).all() and not layer.kv_cache.any()


def test_standalone_retry_after_packed_rejection_writes_once(config, layer):
    calls: dict[str, int] = {}
    ops = RVVQKVGAttention(calls, single_token)
    rows = torch.ones(1, 18432, dtype=torch.bfloat16)[:, ::2]
    rows[:, 5120:] = 2
    scratch = torch.empty(1, 4096, dtype=rows.dtype)
    with override_forward_context(step(config, layer)):
        binding = ops.resolve(layer, ops.current(), 1, mode="packed")
        assert binding is not None
        assert not ops.decode(layer, rows, binding, scratch)
        # The unfused layer recomputes its projection into contiguous rows.
        output, gate = ops.forward(layer, rows.contiguous())
    assert output.eq(1).all()
    assert gate.eq(2).all()
    assert layer.kv_cache.sum() == 1024
    assert calls == {"rvv_full_attn_eager_decode": 1, "rvv_full_attn_packed_decode": 1}


def test_dynamic_causal_and_hooks_fall_back(config, layer):
    ops = RVVQKVGAttention({}, single_token)
    ctx = step(config, layer)
    name = layer.layer_name
    metadata = ctx.attn_metadata[name]
    for updated in [
        replace(metadata, dynamic_causal=torch.tensor([True])),
        replace(metadata, causal=False),
        replace(metadata, scheduler_metadata=None),
    ]:
        current = ops.current(replace(ctx, attn_metadata={name: updated}))
        assert ops.resolve(layer, current, 1, mode="packed") is None
        assert ops.resolve(layer, current, 1) is not None
    assert ops.resolve(layer, ops.current(ctx), 2) is None
    with layer.register_forward_hook(lambda *args: None):
        assert ops.resolve(layer, ops.current(ctx), 1) is None
    assert ops.resolve(layer, ops.current(ctx), 1) is not None
    layer.kv_cache_update_bypass = True
    assert ops.resolve(layer, ops.current(ctx), 1) is None


def test_incompatible_geometry_does_not_enter_qkvg(config):
    with set_current_vllm_config(config):
        layer = Attention(
            8,
            128,
            1 / 128**0.5,
            num_kv_heads=2,
            prefix="small",
            attn_backend=CPUAttentionBackend,
        )
    ops = RVVQKVGAttention({}, single_token)
    assert ops.resolve(layer, ops.current(step(config, layer)), 1) is None


def test_partial_step_and_missing_operator_cannot_enter_full_block(config, layer):
    ctx = step(config, layer)
    name = layer.layer_name
    ops = RVVQKVGAttention({}, None)
    ordinary = ops.current(ctx)
    assert ops.resolve(layer, ordinary, 1, mode="packed") is None
    assert ops.resolve(layer, ordinary, 1) is not None
    assert ops.resolve(layer, ops.current(replace(ctx, slot_mapping={})), 1) is None
    assert ops.current(replace(ctx, attn_metadata=[ctx.attn_metadata])) is None
    metadata = replace(ctx.attn_metadata[name], max_query_len=2, num_actual_tokens=2)
    mixed = ops.current(replace(ctx, attn_metadata={name: metadata}))
    assert ops.resolve(layer, mixed, 2) is None
    assert ops.resolve(layer, mixed, 2, mode="prefill") is not None
