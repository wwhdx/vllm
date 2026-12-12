# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import platform
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

from vllm.logger import init_logger
from vllm.v1.worker.cpu.sampler import CPUSampler, SamplerOutput

from .rvv_moe_codec import _codec_huge_page_size, _codec_payload

logger = init_logger(__name__)


def _p870_isa_extensions() -> set[str]:
    if platform.machine() != "riscv64":
        return set()
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text()
    except OSError:
        return set()

    # EVB2 firmware does not advertise Xsfvqdotq. Match the tested P870
    # revision on every hart that could execute the OpenMP projection.
    harts = []
    for block in cpuinfo.split("\n\n"):
        fields = {
            key.strip(): value.strip()
            for key, _, value in (line.partition(":") for line in block.splitlines())
        }
        if "processor" in fields:
            harts.append(fields)
    if not harts or not all(
        hart.get("mvendorid") == "0x489"
        and hart.get("marchid") == "0x8000000000000109"
        and hart.get("mimpid") == "0x14250606"
        for hart in harts
    ):
        return set()
    return set.intersection(*(set(hart.get("isa", "").split("_")) for hart in harts))


def greedy_lm_head_dispatch(library, runner, calls):
    prepare = getattr(library, "rvv_prepare_lm_head_greedy_bf16", None)
    select = getattr(library, "rvv_lm_head_greedy_bf16", None)
    extensions = _p870_isa_extensions()
    if prepare is None or select is None or not {"zvbb", "zvfbfwma"} <= extensions:
        logger.info("RVV greedy LM head requires the EVB2 P870 dot kernel")
        return nullcontext()

    from vllm.v1.worker.cpu.standalone_model_runner import StandaloneCPUModelRunner

    if (
        not isinstance(runner, StandaloneCPUModelRunner)
        or runner.parallel_config.world_size_across_dp != 1
        or runner.vllm_config.speculative_config is not None
        or runner.vllm_config.lora_config is not None
        or library.rvv_bf16_tile() != 16
    ):
        return nullcontext()

    model = runner.model.language_model
    processor = model.logits_processor
    decode = getattr(getattr(model.lm_head, "cpu_linear", None), "rvv_decode", None)
    if decode is None:
        return nullcontext()
    weight = decode.weight
    n, k = weight.shape
    if (
        weight.dtype != torch.bfloat16
        or k != 2048
        or not n
        or n % 16
        or processor.org_vocab_size != n
        or processor.logits_as_input
        or processor.scale != 1.0
        or processor.soft_cap is not None
        or processor.head_dtype not in (None, torch.bfloat16)
    ):
        return nullcontext()

    max_rows = min(8, runner.scheduler_config.max_num_seqs)
    page_size = _codec_huge_page_size()

    def prepare_layout(encode, project, size):
        if encode is None or project is None:
            return None
        encode.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_long]
        project.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_long] * 2
        encode.restype = project.restype = ctypes.c_int
        packed = _codec_payload(size, page_size)
        bounds = torch.empty((n, 3), dtype=torch.float32)
        if not encode(weight.data_ptr(), packed.data_ptr(), bounds.data_ptr(), n):
            return None
        return project, packed, bounds

    # The compact tile saves DDR reads for single requests. Short batches
    # frequently include concentrated rows, so use the shared byte projection.
    compact = None
    if "zvbc" in extensions:
        compact = prepare_layout(
            getattr(library, "rvv_prepare_lm_head_greedy6_bf16", None),
            getattr(library, "rvv_lm_head_greedy6_bf16", None),
            n * k * 3 // 4,
        )
    byte_layout = None
    if compact is None or max_rows > 1:
        byte_layout = prepare_layout(prepare, select, n * k)
    if byte_layout is None and compact is None:
        return nullcontext()
    if byte_layout is None:
        max_rows = 1
    upper = torch.empty((max_rows, n), dtype=torch.bfloat16)
    calls["rvv_lm_head_greedy_bytes"] = upper.nbytes + sum(
        layout[1].nbytes + layout[2].nbytes
        for layout in (compact, byte_layout)
        if layout is not None
    )
    logger.info(
        "RVV greedy LM head prepared %d bytes for up to %d requests",
        calls["rvv_lm_head_greedy_bytes"],
        max_rows,
    )

    baseline = runner.sample

    def project(layout, values, winners, width):
        select, packed, bounds = layout
        return select(
            values.data_ptr(),
            weight.data_ptr(),
            packed.data_ptr(),
            bounds.data_ptr(),
            upper.data_ptr(),
            winners.data_ptr(),
            n,
            width,
        )

    def sample(hidden, batch, grammar):
        width = batch.num_reqs
        sampler = runner.sampler
        if (
            grammar is not None
            or batch.has_prefill
            or not 1 <= width <= max_rows
            or batch.num_tokens != width
            or hidden.dtype != torch.bfloat16
            or type(sampler) is not CPUSampler
            or sampler.compute_nans
            or sampler.return_sampling_mask
            or sampler.trace_replay_state is not None
        ):
            return baseline(hidden, batch, grammar)

        indices = batch.idx_mapping_np
        state = sampler.sampling_states
        if (
            sampler.get_logprobs_dims(indices) is not None
            or sampler.needs_logits_processing[indices].any()
            or (state.temperature_np[indices] != 0).any()
            or (state.top_k_np[indices] != n).any()
            or (state.top_p_np[indices] != 1).any()
            or (state.min_p_np[indices] != 0).any()
        ):
            return baseline(hidden, batch, grammar)

        values = hidden[batch.logits_indices].contiguous()
        winners = torch.empty((width, 1), dtype=torch.int64)
        status = 0
        if compact is not None and width == 1:
            status = project(compact, values, winners, width)
            if status == 1:
                key = f"rvv_lm_head_greedy6_batch_{width}"
            elif status == -2:
                key = "rvv_lm_head_greedy6_outlier_batches"
            else:
                key = "rvv_lm_head_greedy6_fallback_batches"
            calls[key] = calls.get(key, 0) + 1
        if status != 1 and byte_layout is not None:
            status = project(byte_layout, values, winners, width)
        if status != 1:
            key = "rvv_lm_head_greedy_fallback_batches"
            calls[key] = calls.get(key, 0) + 1
            return baseline(hidden, batch, grammar)

        key = f"rvv_lm_head_greedy_batch_{width}"
        calls[key] = calls.get(key, 0) + 1
        num_sampled = batch.seq_lens.new_ones(width)
        num_rejected = batch.seq_lens.new_zeros(width)
        output = SamplerOutput(winners, None, None, num_sampled, num_rejected)
        return output, num_sampled, num_rejected

    return patch.object(runner, "sample", sample)
