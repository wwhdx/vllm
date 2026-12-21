# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import ExitStack

import numpy as np
import pytest
import torch

from vllm.config import VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.sample.ops import topk_topp_sampler
from vllm.v1.watermarking.gumbel import GumbelWatermarker
from vllm.v1.worker.cpu.rvv.rvv_sampling_backend import sampling_dispatch
from vllm.v1.worker.cpu.sampler import CPUSampler, CPUWatermarkSampler
from vllm.v1.worker.cpu.states import CPURequestState


def _sampler(watermark=False, k=4, p=0.9):
    device = torch.device("cpu")
    states = CPURequestState(1, 64, 32, 4096, device)
    states.add_request("req", 1, [1], 1, 32)
    args = (VllmConfig(), 1, 4096, device, states)
    if watermark:
        sampler = CPUWatermarkSampler(GumbelWatermarker(key=42, context_width=1), *args)
    else:
        sampler = CPUSampler(*args)
    sampler.add_request(
        0, SamplingParams(top_k=k, top_p=p, seed=7, watermarking=watermark)
    )
    return sampler


def _args(logits):
    idx = torch.tensor([0], dtype=torch.int64)
    return (
        logits.clone(),
        idx,
        idx,
        idx.numpy(),
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        np.ones(1, dtype=np.int64),
    )


def _sample(sampler, logits):
    return sampler.sample(*_args(logits))


@pytest.mark.parametrize("watermark", [False, True])
@pytest.mark.parametrize("close_first", [False, True])
def test_sampling_owner(watermark, close_first):
    first, second = _sampler(watermark), _sampler(watermark)
    logits = torch.linspace(-1, 1, 4096).unsqueeze(0)
    tied = torch.zeros_like(logits)
    baseline = _sample(first, logits)
    baseline_tied = _sample(first, tied)
    default_filter = topk_topp_sampler.apply_top_k_top_p_pytorch
    first_calls: dict[str, int] = {}
    second_calls: dict[str, int] = {}
    key = "rvv_small_top_k_top_p"
    with ExitStack() as a, ExitStack() as b:
        a.enter_context(sampling_dispatch(first, first_calls))
        b.enter_context(sampling_dispatch(second, second_calls))
        assert topk_topp_sampler.apply_top_k_top_p_pytorch is default_filter
        for sampler in first, second:
            torch.testing.assert_close(
                _sample(sampler, logits), baseline, rtol=0, atol=0
            )
            torch.testing.assert_close(
                _sample(sampler, tied), baseline_tied, rtol=0, atol=0
            )
        assert first_calls == second_calls == {key: 1}
        (a if close_first else b).close()
        for sampler in first, second:
            torch.testing.assert_close(
                _sample(sampler, logits), baseline, rtol=0, atol=0
            )
        assert first_calls[key] == (1 if close_first else 2)
        assert second_calls[key] == (2 if close_first else 1)
    for sampler in first, second:
        torch.testing.assert_close(_sample(sampler, logits), baseline, rtol=0, atol=0)
    assert first_calls[key] + second_calls[key] == 3
    assert topk_topp_sampler.apply_top_k_top_p_pytorch is default_filter


@pytest.mark.parametrize("k,p", [(0, 1.0), (0, 0.9), (8, 1.0), (33, 0.9)])
def test_sampling_fallback(k, p):
    sampler = _sampler(k=k, p=p)
    logits = torch.linspace(-1, 1, 4096).unsqueeze(0)
    baseline = _sample(sampler, logits)
    calls: dict[str, int] = {}
    with sampling_dispatch(sampler, calls):
        torch.testing.assert_close(_sample(sampler, logits), baseline, rtol=0, atol=0)
    assert not calls


@pytest.mark.parametrize("watermark", [False, True])
def test_cpu_filter_reaches_both_sampling_paths(watermark):
    sampler = _sampler(watermark)
    states = sampler.sampling_states
    assert states.top_k_top_p_filter is topk_topp_sampler.apply_top_k_top_p
    logits = torch.linspace(-1, 1, 4096).unsqueeze(0)

    def filter_first(logits, k, p, has_topp_only_rows=True):
        assert k.tolist() == [4] and p.tolist() == pytest.approx([0.9])
        assert not has_topp_only_rows
        logits[:, 1:] = -torch.inf
        return logits

    expected = torch.zeros_like(logits, dtype=torch.bool)
    expected[:, 0] = True
    states.top_k_top_p_filter = filter_first
    direct = sampler.apply_sampling_params(*_args(logits))
    assert torch.equal(torch.isfinite(direct), expected)
    with sampling_dispatch(sampler, {}):
        assert _sample(sampler, logits)[0].item() == 0
    assert states.top_k_top_p_filter is filter_first


def test_filter_replaced_during_runtime():
    sampler = _sampler()
    states = sampler.sampling_states

    def keep_all(logits, k, p, has_topp_only_rows=True):
        return logits

    with sampling_dispatch(sampler, {}):
        assert states.top_k_top_p_filter is not topk_topp_sampler.apply_top_k_top_p
        states.top_k_top_p_filter = keep_all
    assert states.top_k_top_p_filter is keep_all
    logits = torch.linspace(-1, 1, 4096).unsqueeze(0)
    assert torch.equal(_sample(sampler, logits)[1], logits)
