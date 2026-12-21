# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""KV allocation for native RVV workers, exercised without RVV instructions."""

import ctypes
import mmap
import platform
import sys
from contextlib import ExitStack, nullcontext

import pytest
import torch

from vllm.config import KVTransferConfig, VllmConfig
from vllm.utils.rvv_registry import RVV_PROFILES
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
)
from vllm.v1.worker.cpu.attn_utils import init_kv_cache


@pytest.mark.parametrize(
    "case",
    [
        "native",
        "no_context",
        "denied",
        "unsupported",
        "missing_symbol",
        "small",
        "transfer",
        "custom_pool",
        "other_worker",
        "other_arch",
        "other_os",
    ],
)
def test_rvv_kv_backing(monkeypatch, case):
    config = VllmConfig()
    config.cache_config.kv_cache_layout = "LBHNC"
    if case != "other_worker":
        config.parallel_config.worker_cls = RVV_PROFILES[0].worker_cls
    if case == "transfer":
        config.kv_transfer_config = KVTransferConfig()
    context = None if case == "no_context" else nullcontext()
    if case == "custom_pool":
        context = ExitStack()

    spec = FullAttentionSpec(
        block_size=32, num_kv_heads=2, head_size=256, dtype=torch.bfloat16
    )
    blocks = 1 if case == "small" else 65
    stride = blocks * spec.page_size_bytes
    layers = ["layer.0", "layer.1"]
    plan = KVCacheConfig(
        num_blocks=blocks,
        kv_cache_tensors=[
            KVCacheTensor(2 * stride, layers, stride, spec.page_size_bytes)
        ],
        kv_cache_groups=[KVCacheGroupSpec(layers, spec)],
    )
    advised = []

    class Kernel:
        @staticmethod
        def madvise(addr, length, advice):
            advised.append((addr.value, length.value, advice))
            # A write at advice time must be cleared by first-touch zeroing.
            assert 0 < length.value <= 2 * stride
            ctypes.c_ubyte.from_address(addr.value + length.value // 2).value = 7
            return -1 if case == "denied" else 0

    machine = "aarch64" if case == "other_arch" else "riscv64"
    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setattr(sys, "platform", "darwin" if case == "other_os" else "linux")
    monkeypatch.setattr(ctypes, "CDLL", lambda _: Kernel())
    if case == "missing_symbol":
        monkeypatch.setattr(ctypes, "CDLL", lambda _: object())
    if case == "unsupported":
        monkeypatch.delattr(mmap, "MADV_HUGEPAGE", raising=False)
    elif not hasattr(mmap, "MADV_HUGEPAGE"):
        monkeypatch.setattr(mmap, "MADV_HUGEPAGE", 14, raising=False)
    caches = init_kv_cache({}, plan, torch.device("cpu"), [32], config, context)
    first, second = (caches[name] for name in layers)
    assert first.untyped_storage().nbytes() == 2 * stride
    assert first.data_ptr() + stride == second.data_ptr()
    assert not first.view(torch.uint8).count_nonzero()
    assert not second.view(torch.uint8).count_nonzero()
    if case in ("native", "no_context", "denied"):
        page = 2 << 20
        start = first.data_ptr()
        lo = (start + page - 1) // page * page
        hi = (start + 2 * stride) // page * page
        assert advised == [(lo, hi - lo, mmap.MADV_HUGEPAGE)]
    else:
        assert not advised
