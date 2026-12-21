# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Private, contiguous CPU storage for RVV weights and reusable workspaces."""

import ctypes
import mmap
from pathlib import Path

import torch


def huge_page_size() -> int:
    if not hasattr(mmap, "MADV_HUGEPAGE"):
        return 0
    try:
        size = int(
            Path("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size").read_text()
        )
    except (OSError, ValueError):
        return 0
    return size if size > mmap.PAGESIZE and size % mmap.PAGESIZE == 0 else 0


def private_buffer(count: int, dtype: torch.dtype, page_size: int) -> torch.Tensor:
    """Advise only a new anonymous mapping. Never change an allocator-owned page."""
    size = count * dtype.itemsize
    if page_size > mmap.PAGESIZE and size >= page_size:
        try:
            buf = mmap.mmap(
                -1, size + page_size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
            )
            base = ctypes.addressof(ctypes.c_ubyte.from_buffer(buf))
            offset = -base % page_size
            buf.madvise(mmap.MADV_HUGEPAGE, offset, size // page_size * page_size)
            # frombuffer keeps the mapping alive, including for downstream views.
            return torch.frombuffer(buf, dtype=dtype, count=count, offset=offset)
        except (AttributeError, OSError):
            pass
    return torch.empty(count, dtype=dtype, device="cpu")
