# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Host tests for private RVV projections. No device library is opened."""

import gc
import mmap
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


def test_distinct_shared_projection_storage():
    pacc = PACCLinearBackend.__new__(PACCLinearBackend)
    pacc.page_size = PAGE
    pacc.calls = {}
    pacc.library = Mock()
    pacc.offload_shared_expert = True
    pacc.gemm_shared_paired = Mock()
    pacc.pack_paired = Mock(return_value=0)
    weight = torch.ones((1024, 2048), dtype=torch.bfloat16)
    result = pacc.prepare(weight)
    assert result is not None and result.shared_paired is not None
    buffers = (weight, result.tensor, result.shared_paired)
    assert len({x.data_ptr() for x in buffers}) == 3
    assert all(x.shape == weight.shape and x.is_contiguous() for x in buffers)
    assert pacc.calls["pacc_bf16_weight_bytes"] == 2 * weight.nbytes
