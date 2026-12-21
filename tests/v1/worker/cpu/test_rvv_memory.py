# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Host tests for private RVV projections. No device library is opened."""

import gc
import mmap
from threading import Lock, local
from unittest.mock import Mock, patch

import pytest
import torch

from vllm.v1.worker.cpu.rvv import rvv_memory
from vllm.v1.worker.cpu.rvv.rvv_moe_codec import _codec_payload
from vllm.v1.worker.cpu.rvv.rvv_pacc_backend import PACCLinearBackend

PAGE = 2 << 20


@pytest.mark.parametrize("dtype", [torch.uint8, torch.bfloat16, torch.float32])
@pytest.mark.skipif(
    not hasattr(mmap, "MADV_HUGEPAGE"), reason="requires Linux THP advice"
)
def test_mapped_view_lifetime(dtype):
    count = PAGE // dtype.itemsize + 37
    parent = rvv_memory.private_buffer(count, dtype, PAGE)
    assert parent.data_ptr() % PAGE == 0
    assert parent.device.type == "cpu" and parent.dtype == dtype
    assert parent.is_contiguous() and parent.numel() == count
    parent.fill_(4)
    view = parent[1:]
    del parent
    gc.collect()
    view[-1] = 9
    assert view[0].item() == 4 and view[-1].item() == 9


@pytest.mark.parametrize("value", ["", "n/a", "-1", "4096", "32769", OSError()])
def test_unavailable_page_size(value):
    with patch.object(rvv_memory.Path, "read_text") as read:
        if isinstance(value, OSError):
            read.side_effect = value
        else:
            read.return_value = value
        assert rvv_memory.huge_page_size() == 0


def test_fallback_and_small_buffers():
    with patch.object(mmap, "mmap", side_effect=OSError) as alloc:
        assert rvv_memory.private_buffer(0, torch.uint8, PAGE).numel() == 0
        assert _codec_payload(PAGE, 0).nbytes == PAGE
        assert _codec_payload(PAGE - 1, PAGE).nbytes == PAGE - 1
        alloc.assert_not_called()
        buf = _codec_payload(PAGE, PAGE)
        alloc.assert_called_once()
        assert buf.dtype == torch.uint8 and buf.numel() == PAGE
        buf.fill_(7)
        assert buf[-1].item() == 7


def test_shared_inputs_are_private_and_reusable():
    pacc = PACCLinearBackend.__new__(PACCLinearBackend)
    pacc.page_size = PAGE
    pacc.packed_x = None
    first = pacc._packed_input(512, 2048)
    assert first.numel() == 512 * 2048 and not first.any()
    assert pacc._packed_input(511, 2048) is first
    first.fill_(17)
    larger = pacc._packed_input(513, 2048)
    assert larger is not first and larger.numel() == 576 * 2048
    assert not larger.any() and first[42].item() == 17


def _shared_backend():
    pacc = PACCLinearBackend.__new__(PACCLinearBackend)
    pacc.page_size = PAGE
    pacc.calls = {}
    pacc.devices = object()
    pacc.lock = Lock()
    pacc.library = Mock()
    pacc.offload_shared_expert = True
    pacc.gemm_shared_paired = Mock(return_value=0)
    pacc.pack_paired = Mock(return_value=0)
    pacc._shared_input = local()
    pacc._packed_shared_input = None
    pacc.fp32 = pacc.packed_x = None
    return pacc


@pytest.mark.parametrize(("n", "k"), [(1024, 2048), (2048, 512)])
def test_single_shared_projection_storage(n, k):
    pacc = _shared_backend()
    weight = torch.ones((n, k), dtype=torch.bfloat16)
    result = pacc.prepare(weight)
    assert result is not None and result.shared_paired is result.tensor
    assert result.tensor.data_ptr() != weight.data_ptr()
    assert result.tensor.shape == weight.shape and result.tensor.is_contiguous()
    assert pacc.calls["pacc_bf16_weight_bytes"] == weight.nbytes
    pacc.library.rvv_pacc_pack_bf16.assert_not_called()
    pacc.pack_paired.assert_called_once()
    x = torch.zeros((128, k), dtype=weight.dtype)
    y = torch.empty((128, n), dtype=weight.dtype)
    assert pacc.run(x, result, y, 128, k, n)
    args = pacc.gemm_shared_paired.call_args.args
    assert args[2] == result.tensor.data_ptr() and args[-1] is False
    assert pacc.fp32 is None
    pacc.gemm_shared_paired.return_value = -22
    assert not pacc.run(x, result, y, 128, k, n)
    pacc.library.rvv_pacc_gemm_bf16.assert_not_called()


def test_reuse_consumes_only_the_matching_router_input():
    pacc = _shared_backend()
    x = torch.zeros((512, 2048), dtype=torch.bfloat16)
    y = torch.empty((512, 1024), dtype=x.dtype)
    result = pacc.prepare(torch.ones((1024, 2048), dtype=x.dtype))
    assert result is not None
    pacc._packed_input(*x.shape)
    with pacc.reuse_shared_input(x):
        pacc._packed_shared_input = pacc.shared_input_token(x)
        assert pacc.run(x, result, y, 512, 2048, 1024)
        assert pacc.gemm_shared_paired.call_args.args[-1] is True
        assert pacc.run(x, result, y, 512, 2048, 1024)
        assert pacc.gemm_shared_paired.call_args.args[-1] is False
    assert pacc.calls["pacc_shared_expert_input_reuse"] == 1


def test_shared_projection_without_paired_abi():
    pacc = _shared_backend()
    pacc.gemm_shared_paired = None
    weight = torch.ones((1024, 2048), dtype=torch.bfloat16)
    result = pacc.prepare(weight)
    assert result is not None and result.shared_paired is None
    pacc.library.rvv_pacc_pack_bf16.assert_called_once()
    pacc.pack_paired.assert_not_called()
    x = torch.zeros((128, 2048), dtype=weight.dtype)
    y = torch.empty((128, 1024), dtype=weight.dtype)
    assert pacc.run(x, result, y, 128, 2048, 1024)
    pacc.library.rvv_pacc_gemm_bf16.assert_called_once()
