# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm.v1.worker.cpu.block_table import CPUBlockTables
from vllm.v1.worker.cpu.input_batch import InputBatch, InputBuffers, expand_idx_mapping
from vllm.v1.worker.cpu.rvv.rvv_mmap_experts import _expert_layer_index
from vllm.v1.worker.cpu.rvv.rvv_moe_codec import _is_draft_layer
from vllm.v1.worker.cpu.rvv.rvv_mtp_speculator import (
    DraftKVCache,
    MTPAdaptiveController,
    RVVMtpSpeculator,
    is_greedy_mtp_sampling_params,
)
from vllm.v1.worker.cpu.sampler import verify_greedy_spec_tokens
from vllm.v1.worker.cpu.states import CPURequestState

pytestmark = pytest.mark.cpu_test


def test_expert_layer_match_ignores_mtp_draft():
    assert _expert_layer_index("model.language_model.layers.0.mlp.experts") == 0
    assert _expert_layer_index("mtp.layers.0.mlp.experts") is None
    assert _expert_layer_index("draft_model.model.layers.0.mlp.experts") is None
    assert _is_draft_layer(SimpleNamespace(layer_name="mtp.layers.0.mlp.experts"))
    assert not _is_draft_layer(
        SimpleNamespace(layer_name="model.language_model.layers.0.mlp.experts")
    )


def test_expand_idx_mapping():
    idx = torch.tensor([3, 1], dtype=torch.int64)
    cu = torch.tensor([0, 2, 3], dtype=torch.int32)
    expanded, local = expand_idx_mapping(idx, 3, cu, 2)
    assert expanded.tolist() == [3, 3, 1]
    assert local.tolist() == [0, 1, 0]


def test_rejection_swaps_only_the_selected_recurrent_slots():
    tables = CPUBlockTables([16, 64], 2, 8, [3, 2], torch.device("cpu"))
    tables.append_block_ids(0, ([1, 2, 3], [4, 5]), overwrite=True)
    tables.append_block_ids(1, ([6, 7, 8], [9, 10]), overwrite=True)

    tables.swap_first_two_blocks(1, np.array([1], dtype=np.intp))

    assert tables.block_tables[0].tolist() == [[1, 2, 3], [6, 7, 8]]
    assert tables.block_tables[1].tolist() == [[4, 5], [10, 9]]


def test_adaptive_controller_thresholds_and_metrics():
    controller = MTPAdaptiveController()
    assert not controller.should_initialize(8)
    assert controller.should_initialize(9)
    for _ in range(4):
        controller.record_verification(proposed=1, accepted=0, verify_time_ms=10)
    assert controller.disabled
    assert controller.disabled_reason == "low_acceptance"
    assert controller.metrics["mtp_disabled_reason"] == "low_acceptance"
    assert not controller.should_propose()
    for _ in range(3):
        controller.note_normal_step(duration_ms=50)
    assert controller.disabled
    controller.note_normal_step(duration_ms=50)
    assert not controller.disabled
    controller = MTPAdaptiveController()
    controller.note_normal_step(duration_ms=10)
    assert controller.should_propose(1, require_baseline=True)
    assert not controller.should_propose(4, require_baseline=True)
    for _ in range(5):
        controller.record_verification(
            proposed=1, accepted=1, verify_time_ms=18, draft_time_ms=2
        )
    assert controller.should_propose()
    for _ in range(6):
        controller.record_verification(
            proposed=1, accepted=1, verify_time_ms=20, draft_time_ms=2
        )
    assert controller.disabled_reason == "cost_exceeded"
    assert controller.draft_proposed == 11
    assert controller.draft_accepted == 11
    assert controller.draft_rejected == 0


def test_draft_kv_truncate_and_layout():
    kv = DraftKVCache(max_num_slots=2, max_model_len=8, num_kv_heads=2, head_dim=2)
    keys = torch.ones(2, 2, 2)
    values = torch.full((2, 2, 2), 2.0)
    kv.write(0, [0, 1], keys, values)
    assert kv.lengths[0] == 2
    assert kv.memory_bytes == 2 * 2 * 2 * 2 * 2
    kv.truncate(0, 1)
    assert kv.lengths[0] == 1
    k, v = kv.key_value(0)
    assert k.shape == (1, 2, 2) and v.shape == (1, 2, 2)
    kv.remove(0)
    assert not kv.has_slot(0)


def test_greedy_spec_verification_accept_and_reject():
    logits = torch.tensor(
        [
            [0.0, 5.0, 1.0, 0.0],
            [0.0, 2.0, 4.0, 0.0],
            [0.0, 0.0, 6.0, 0.0],
            [0.0, 0.0, 0.0, 7.0],
        ]
    )
    st = CPURequestState(
        max_num_reqs=4,
        max_model_len=16,
        max_num_batched_tokens=16,
        vocab_size=4,
        device=torch.device("cpu"),
        num_speculative_tokens=1,
    )
    st.prefill_len_np[:] = 5
    st.add_request("r0", 5, [1] * 6, 5, 10)
    st.add_request("r1", 5, [1] * 6, 5, 10)
    idx0 = st.req_id_to_index["r0"]
    idx1 = st.req_id_to_index["r1"]
    buffers = InputBuffers(4, 16, torch.device("cpu"))
    batch = InputBatch.make_dummy(2, 4, buffers)
    batch.req_ids = ["r0", "r1"]
    batch.idx_mapping = torch.tensor([idx0, idx1], dtype=torch.int64)
    batch.idx_mapping_np = np.array([idx0, idx1], dtype=np.intp)
    cu = torch.tensor([0, 2, 4], dtype=torch.int32)
    batch.cu_num_logits = cu
    batch.cu_num_logits_np = cu.numpy()
    batch.expanded_idx_mapping = expand_idx_mapping(batch.idx_mapping, 4, cu, 2)[0]
    batch.input_ids[:4] = torch.tensor([0, 1, 0, 1], dtype=torch.int32)
    batch.logits_indices = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    batch.seq_lens.copy_(torch.tensor([7, 7], dtype=torch.int32))
    batch.prefill_len_np = np.array([5, 5], dtype=np.int32)
    batch.num_scheduled_tokens = np.array([2, 2], dtype=np.int32)
    batch.num_draft_tokens_per_req = np.array([1, 1], dtype=np.int32)
    batch.num_draft_tokens = 2
    sampled, num_sampled, num_rejected = verify_greedy_spec_tokens(logits, batch, st)
    assert sampled.tolist() == [[1, 2], [2, 0]]
    assert num_sampled.tolist() == [2, 1]
    assert num_rejected.tolist() == [0, 1]


def test_sampling_eligibility():
    base = dict(
        temperature=0.0,
        logprobs=None,
        prompt_logprobs=None,
        prompt_logprob_token_ids=None,
        logprob_token_ids=None,
        structured_outputs=None,
        logit_bias=None,
        bad_words=None,
        _bad_words_token_ids=None,
        allowed_token_ids=None,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        trace_decode_token_ids=None,
        watermarking=False,
    )
    assert is_greedy_mtp_sampling_params(SimpleNamespace(**base))
    for key, value in (
        ("temperature", 0.7),
        ("logprobs", 1),
        ("structured_outputs", object()),
        ("logit_bias", {1: 0.0}),
    ):
        assert not is_greedy_mtp_sampling_params(
            SimpleNamespace(**(base | {key: value}))
        )


class _DummyAttn(torch.nn.Module):
    num_heads = 2
    num_kv_heads = 1
    head_size = 4


class _DummyDraft(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = _DummyAttn()
        self.seen_rows: list[int] = []

    def forward(self, input_ids, positions, hidden_states):
        rows = hidden_states.shape[0]
        self.seen_rows.append(rows)
        q = torch.ones(rows, 8, dtype=torch.bfloat16)
        k = torch.ones(rows, 4, dtype=torch.bfloat16)
        v = torch.ones(rows, 4, dtype=torch.bfloat16)
        out = self.attn(q, k, v)
        assert out.shape == (rows, 8)
        return hidden_states + 1

    def compute_logits(self, hidden):
        logits = torch.zeros((hidden.shape[0], 20), dtype=torch.float32)
        logits[:, 5] = 1.0
        return logits


class _Config:
    def __init__(self):
        self.model_config = SimpleNamespace(
            hf_text_config=SimpleNamespace(
                num_key_value_heads=1, head_dim=4, hidden_size=8
            ),
            dtype=torch.bfloat16,
            max_model_len=32,
        )
        self.scheduler_config = SimpleNamespace(max_num_seqs=2)
        self.speculative_config = SimpleNamespace(
            method="mtp", num_speculative_tokens=1
        )
        self.parallel_config = SimpleNamespace(rank=0, world_size=1)
        self.compilation_config = SimpleNamespace(static_forward_context={})


class _Runner:
    def __init__(self):
        self.vllm_config = _Config()
        self.device = torch.device("cpu")
        self.max_num_reqs = 2
        self.max_model_len = 32
        self.req_states = SimpleNamespace(
            max_seq_len=np.array([12, 12], dtype=np.int32),
            total_len=np.array([3, 3], dtype=np.int32),
            all_token_ids=torch.tensor(
                [[1, 2, 7, 0, 0], [1, 2, 3, 0, 0]], dtype=torch.int32
            ),
            last_sampled_tokens=torch.tensor([[7], [8]], dtype=torch.int64),
            prompt_len=torch.tensor([2, 2], dtype=torch.int32),
            prefill_len=torch.tensor([2, 2], dtype=torch.int32),
        )
        self.greedy_lm_head_project = None


def _simple_sampling_params():
    return SimpleNamespace(
        temperature=0.0,
        logprobs=None,
        prompt_logprobs=None,
        prompt_logprob_token_ids=None,
        logprob_token_ids=None,
        structured_outputs=None,
        logit_bias=None,
        bad_words=None,
        _bad_words_token_ids=None,
        allowed_token_ids=None,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        trace_decode_token_ids=None,
        watermarking=False,
    )


def _stage_batch(
    positions,
    input_ids,
    query_start_loc,
    num_scheduled,
    seq_lens,
    prefill_len,
    computed_prefill,
    num_draft=None,
):
    return SimpleNamespace(
        query_start_loc_np=np.array(query_start_loc, dtype=np.int32),
        num_scheduled_tokens=np.array(num_scheduled, dtype=np.int32),
        idx_mapping_np=np.array([0], dtype=np.intp),
        req_ids=["r0"],
        positions=torch.tensor(positions, dtype=torch.int64),
        input_ids=torch.tensor(input_ids, dtype=torch.int32),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        prefill_len_np=np.array(prefill_len, dtype=np.int32),
        num_computed_prefill_tokens_np=np.array(computed_prefill, dtype=np.int32),
        num_draft_tokens_per_req=(
            None if num_draft is None else np.array(num_draft, dtype=np.int32)
        ),
    )


def test_speculator_prefill_validation_and_reject_flow():
    runner = _Runner()
    draft = _DummyDraft()
    speculator = RVVMtpSpeculator(
        runner, runner.vllm_config, runner.device, draft_model=draft
    )
    speculator.load_model()
    speculator.add_request("r0", 0, _simple_sampling_params())
    batch = _stage_batch([0, 1], [1, 2], [0, 2], [2], [2], [2], [0])
    speculator.stage_step(
        hidden_states=torch.ones((2, 8), dtype=torch.bfloat16),
        input_batch=batch,
        num_sampled=torch.tensor([1], dtype=torch.int32),
        num_rejected=torch.tensor([0], dtype=torch.int32),
    )
    first = speculator.take_draft_token_ids()
    assert first is not None
    assert first.req_ids == ["r0"] and first.draft_token_ids == [[5]]
    assert speculator.take_draft_token_ids() is None
    assert speculator.draft_kv.lengths[0] == 2

    runner.req_states.last_sampled_tokens[0, 0] = 9
    batch2 = _stage_batch([2, 3], [7, 5], [0, 2], [2], [4], [2], [2], num_draft=[1])
    speculator.stage_step(
        hidden_states=torch.ones((2, 8), dtype=torch.bfloat16),
        input_batch=batch2,
        num_sampled=torch.tensor([2], dtype=torch.int32),
        num_rejected=torch.tensor([0], dtype=torch.int32),
    )
    second = speculator.take_draft_token_ids()
    assert second is not None
    assert second.draft_token_ids == [[5]]
    assert speculator.draft_kv.lengths[0] == 4

    runner.req_states.last_sampled_tokens[0, 0] = 11
    batch3 = _stage_batch([4, 5], [9, 5], [0, 1], [2], [6], [2], [2], num_draft=[1])
    speculator.stage_step(
        hidden_states=torch.ones((2, 8), dtype=torch.bfloat16),
        input_batch=batch3,
        num_sampled=torch.tensor([1], dtype=torch.int32),
        num_rejected=torch.tensor([1], dtype=torch.int32),
    )
    third = speculator.take_draft_token_ids()
    assert third is not None
    assert third.draft_token_ids == [[5]]
    # Rejected row is never written into draft KV.
    assert speculator.draft_kv.lengths[0] == 5
    assert speculator.get_metrics()["draft_step_ms_median"] is not None


def test_speculator_skips_short_output_initialization():
    runner = _Runner()
    runner.req_states.max_seq_len[:] = 5  # remaining after first token = 2
    speculator = RVVMtpSpeculator(
        runner, runner.vllm_config, runner.device, draft_model=_DummyDraft()
    )
    speculator.load_model()
    speculator.add_request("r0", 0, _simple_sampling_params())
    batch = _stage_batch([0, 1], [1, 2], [0, 2], [2], [2], [2], [0])
    speculator.stage_step(
        hidden_states=torch.ones((2, 8), dtype=torch.bfloat16),
        input_batch=batch,
        num_sampled=torch.tensor([1], dtype=torch.int32),
        num_rejected=torch.tensor([0], dtype=torch.int32),
    )
    assert speculator.take_draft_token_ids() is None
    assert speculator.get_metrics()["short_output_skips"] == 1


def test_mixed_batch_keeps_draft_cache_current_without_partial_verification():
    runner = _Runner()
    speculator = RVVMtpSpeculator(runner, draft_model=_DummyDraft())
    speculator.load_model()
    speculator.add_request("r0", 0, _simple_sampling_params())
    speculator.add_request("r1", 1, SimpleNamespace(temperature=0.7))
    batch = _stage_batch(
        [0, 1, 0, 1], [1, 2, 1, 2], [0, 2, 4], [2, 2], [2, 2], [2, 2], [0, 0]
    )
    batch.idx_mapping_np = np.array([0, 1], dtype=np.intp)
    batch.req_ids = ["r0", "r1"]
    speculator.stage_step(
        hidden_states=torch.ones((4, 8), dtype=torch.bfloat16),
        input_batch=batch,
        num_sampled=torch.tensor([1, 1], dtype=torch.int32),
        num_rejected=torch.zeros(2, dtype=torch.int32),
    )
    assert speculator.take_draft_token_ids() is None
    assert speculator.draft_kv.lengths.tolist() == [2, 0]


def test_mtp_config_whitelist(tmp_path, monkeypatch):
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.rvv_qwen36 import QWEN36, RVV_QWEN36_WORKER
    from vllm.utils.rvv_registry import resolve_rvv_plan

    monkeypatch.setattr("platform.machine", lambda: "riscv64")
    monkeypatch.setenv("RVV_PACC", "0")
    monkeypatch.delenv("RVV_CPU_LIBRARY", raising=False)
    monkeypatch.delenv("RVV_MOE_ROUTER_LIBRARY", raising=False)
    library = Mock()
    library.rvv_bf16_tile.return_value = 16
    import ctypes

    is_file = Path.is_file
    read_text = Path.read_text

    def read(path, *args, **kwargs):
        if path == Path("/proc/cpuinfo"):
            return "isa : rv64imafdcv_zvbb_zvfbfwma\n"
        return read_text(path, *args, **kwargs)

    class DeviceLibrary(ctypes.CDLL):
        def __new__(cls, name, *args, **kwargs):
            if name == str(QWEN36.library):
                return library
            return super().__new__(cls)

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(
        Path,
        "is_file",
        lambda path: path in (QWEN36.library, QWEN36.router) or is_file(path),
    )
    monkeypatch.setattr(ctypes, "CDLL", DeviceLibrary)

    config = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "dtype": "bfloat16",
            "attn_output_gate": True,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    base = dict(
        model=str(tmp_path),
        language_model_only=True,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=512,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
    )
    args = EngineArgs(
        **base,
        speculative_config={"method": "mtp", "num_speculative_tokens": 1},
    )
    plan = resolve_rvv_plan(args, args.create_model_config())
    assert plan.profile is QWEN36 and plan.mtp and not plan.hybrid_cache
    fake_spec = SimpleNamespace(method="mtp", num_speculative_tokens=1, model=None)
    parallel = SimpleNamespace(world_size_across_dp=1, worker_cls="auto")
    model = args.create_model_config()
    plan.configure_worker(
        model, parallel, speculative=True, speculative_config=fake_spec
    )
    assert parallel.worker_cls == RVV_QWEN36_WORKER and model.enforce_eager
    if not importlib.util.find_spec("compressed_tensors"):
        return
    engine_config = args.create_engine_config()
    assert engine_config.parallel_config.worker_cls == RVV_QWEN36_WORKER
    assert not engine_config.cache_config.enable_prefix_caching
    assert engine_config.cache_config.mamba_cache_mode == "none"

    for change in (
        {"speculative_config": {"method": "ngram"}},
        {"speculative_config": {"method": "mtp", "num_speculative_tokens": 2}},
        {
            "speculative_config": {"method": "mtp", "num_speculative_tokens": 1},
            "async_scheduling": True,
        },
    ):
        invalid = EngineArgs(**base, **change)
        assert resolve_rvv_plan(invalid, invalid.create_model_config()).profile is None
