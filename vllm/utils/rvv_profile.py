# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Model and library requirements for the single-worker RVV backend."""

import ctypes
import os
import platform
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import ModelConfig


def supports_rvv_hardware(library: Path) -> bool:
    if platform.machine() != "riscv64":
        return False
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text()
        isas = [
            value.strip().split("_")
            for key, _, value in (line.partition(":") for line in cpuinfo.splitlines())
            if key.strip() == "isa" and value
        ]
        required = {"zvbb", "zvfbfwma"}
        if not isas or not all(required.issubset(isa) for isa in isas):
            return False
        tile = ctypes.CDLL(str(library)).rvv_bf16_tile
        tile.argtypes = []
        tile.restype = ctypes.c_long
        return tile() == 16
    except (OSError, AttributeError):
        return False


@dataclass(frozen=True)
class RVVProfile:
    """A model adapter and its bundled libraries. PACC is always optional."""

    name: str
    worker_cls: str
    matches: Callable[["ModelConfig"], bool]
    library: Path
    router: Path | None = None
    pacc: Path | None = None
    hybrid_cache: bool = False

    def has_bundled_libraries(self) -> bool:
        if self.router is not None and (
            "RVV_MOE_ROUTER_LIBRARY" in os.environ or not self.router.is_file()
        ):
            return False
        return "RVV_CPU_LIBRARY" not in os.environ and self.library.is_file()

    def bundled_available(self) -> bool:
        return self.has_bundled_libraries() and supports_rvv_hardware(self.library)


def is_rvv_mtp_speculation(
    *,
    speculative_method: str | None,
    num_speculative_tokens: int | None,
    async_scheduling: bool = False,
    speculative_model: str | None = None,
) -> bool:
    """Whether the bounded first-stage CPU/RVV MTP route accepts a draft."""
    return (
        speculative_method == "mtp"
        and num_speculative_tokens == 1
        and not async_scheduling
        and speculative_model is None
    )


def supports_rvv_execution(
    *,
    world_size: int,
    speculative: bool,
    kv_transfer: bool,
    lora: bool,
    speculative_method: str | None = None,
    num_speculative_tokens: int | None = None,
    async_scheduling: bool = False,
    speculative_model: str | None = None,
) -> bool:
    if world_size != 1 or kv_transfer or lora:
        return False
    if not speculative:
        return True
    return is_rvv_mtp_speculation(
        speculative_method=speculative_method,
        num_speculative_tokens=num_speculative_tokens,
        async_scheduling=async_scheduling,
        speculative_model=speculative_model,
    )
