# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""First-touch policy for private RVV CPU KV storage."""

import ctypes
import mmap
import platform
import sys
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext, suppress
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def rvv_kv_cache_allocator(
    config: "VllmConfig",
    device: torch.device,
    context: AbstractContextManager | None,
) -> Callable[[int], torch.Tensor] | None:
    """Use the ordinary allocator for other workers or externally managed pools."""
    if (
        device.type != "cpu"
        or sys.platform != "linux"
        or platform.machine() != "riscv64"
        or not hasattr(mmap, "MADV_HUGEPAGE")
        or config.kv_transfer_config is not None
        # Worker.initialize_from_config passes a plain nullcontext on CPU.
        or (context is not None and type(context) is not nullcontext)
    ):
        return None

    from vllm.utils.rvv_registry import RVV_PROFILES

    if not any(config.parallel_config.worker_cls == p.worker_cls for p in RVV_PROFILES):
        return None

    def allocate(size: int) -> torch.Tensor:
        buf = torch.empty(size, dtype=torch.int8, device=device)
        # Only advise whole 2 MiB regions inside this allocation. Keep the
        # allocator's partial first and last pages under the original policy.
        page = 2 << 20
        ptr = buf.data_ptr()
        start = (ptr + page - 1) // page * page
        end = (ptr + size) // page * page
        if start < end and not buf.is_shared():
            # Missing libc support and a kernel refusal both leave a normal
            # Torch allocation. Always zero it before handing it to the layers.
            with suppress(AttributeError, OSError):
                ctypes.CDLL(None).madvise(
                    ctypes.c_void_p(start),
                    ctypes.c_size_t(end - start),
                    mmap.MADV_HUGEPAGE,
                )
        return buf.zero_()

    return allocate
