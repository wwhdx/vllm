# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Run Qwen3.6 projections and GDN prefill work on EVB2's four PACCs."""

import ctypes
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock, local

import torch

from vllm.logger import init_logger

from .rvv_memory import huge_page_size, private_buffer

logger = init_logger(__name__)


@dataclass(frozen=True)
class PACCProjectionWeight:
    tensor: torch.Tensor
    router_bounds: int | None = None
    shared_paired: torch.Tensor | None = None


class PACCLinearBackend:
    # This sweep measures prepacked weights and includes activation packing,
    # completion, and output narrowing. Below 64 rows the wide GDN projection
    # is either slower than the CPU kernel or too close to prefer an offload.
    paired_projections = {(12288, 2048), (9216, 2048)}
    projections = paired_projections | {(2048, 4096)}
    shared_expert_projections = {(1024, 2048), (2048, 512)}
    router_projection = (256, 2048)
    min_rows = 64

    def __init__(
        self,
        path: Path,
        calls: dict[str, int],
        *,
        offload_moe: bool,
        cpu_library: ctypes.CDLL | None = None,
    ):
        if not path.is_file():
            raise RuntimeError(f"Qwen3.6 PACC library not found at {path}")
        for device in range(4):
            node = f"/dev/pacc{device}"
            if not os.access(node, os.R_OK | os.W_OK):
                raise RuntimeError(f"Qwen3.6 PACC requires read/write access to {node}")

        self.library = ctypes.CDLL(str(path.resolve()))
        pointer, integer = ctypes.c_void_p, ctypes.c_int
        self.library.rvv_pacc_open.argtypes = [ctypes.POINTER(pointer)]
        self.library.rvv_pacc_open.restype = integer
        self.library.rvv_pacc_close.argtypes = [pointer]
        self.library.rvv_pacc_close.restype = None
        self.library.rvv_pacc_pack_bf16.argtypes = [pointer] * 2 + [integer] * 2
        self.library.rvv_pacc_pack_bf16.restype = None
        self.library.rvv_pacc_gemm_bf16.argtypes = [pointer] * 6 + [integer] * 3
        self.library.rvv_pacc_gemm_bf16.restype = None
        self.router_gemm = getattr(self.library, "rvv_pacc_gemm_router_bf16", None)
        self.router_bounds = getattr(
            self.library, "rvv_pacc_router_weight_bounds_bf16", None
        )
        if self.router_gemm is None or self.router_bounds is None:
            self.router_gemm = self.router_bounds = None
        else:
            self.router_gemm.argtypes = [pointer] * 5 + [integer, ctypes.c_uint]
            self.router_gemm.restype = integer
            self.router_bounds.argtypes = [pointer]
            self.router_bounds.restype = ctypes.c_uint
        self.pack_paired = getattr(self.library, "rvv_pacc_pack_paired_bf16", None)
        self.gemm_paired = getattr(self.library, "rvv_pacc_gemm_paired_bf16", None)
        if self.pack_paired is None or self.gemm_paired is None:
            self.pack_paired = self.gemm_paired = None
        else:
            self.pack_paired.argtypes = [pointer] * 2 + [integer] * 2
            self.pack_paired.restype = integer
            self.gemm_paired.argtypes = [pointer] * 5 + [integer] * 3
            self.gemm_paired.restype = integer
        self.gemm_shared_paired = getattr(
            self.library, "rvv_pacc_gemm_shared_paired_bf16", None
        )
        if self.pack_paired is None:
            self.gemm_shared_paired = None
        if self.gemm_shared_paired is not None:
            self.gemm_shared_paired.argtypes = (
                [pointer] * 5 + [integer] * 3 + [ctypes.c_bool]
            )
            self.gemm_shared_paired.restype = integer
        self.gemm_shared_swiglu = (
            getattr(self.library, "rvv_pacc_gemm_shared_down_swiglu_bf16", None)
            if self.gemm_shared_paired is not None
            else None
        )
        if self.gemm_shared_swiglu is not None:
            self.gemm_shared_swiglu.argtypes = [pointer] * 6 + [integer]
            self.gemm_shared_swiglu.restype = integer
        self.gdn_recurrent = getattr(self.library, "rvv_pacc_gdn_recurrent_bf16", None)
        self.gdn_recurrent_strided = getattr(
            self.library, "rvv_pacc_gdn_recurrent_strided_bf16", None
        )
        self.gdn_recurrent_checkpoints = getattr(
            self.library, "rvv_pacc_gdn_recurrent_checkpoints_strided_bf16", None
        )
        if self.gdn_recurrent is not None:
            self.gdn_recurrent.argtypes = [pointer] * 11 + [ctypes.c_long] * 2
            self.gdn_recurrent.restype = integer
        if self.gdn_recurrent_strided is not None:
            self.gdn_recurrent_strided.argtypes = [pointer] * 11 + [ctypes.c_long] * 3
            self.gdn_recurrent_strided.restype = integer
        if self.gdn_recurrent_checkpoints is not None:
            self.gdn_recurrent_checkpoints.argtypes = [pointer] * 13 + [
                ctypes.c_long
            ] * 3
            self.gdn_recurrent_checkpoints.restype = integer
        self.moe_callback = (
            ctypes.cast(self.library.rvv_pacc_moe_w13_bf16, pointer)
            if offload_moe
            else None
        )
        experts = (
            getattr(self.library, "rvv_pacc_moe_experts_bf16", None)
            if offload_moe
            else None
        )
        self.moe_experts_callback = (
            ctypes.cast(experts, pointer) if experts is not None else None
        )
        grouped_experts = (
            getattr(self.library, "rvv_pacc_moe_grouped_experts_bf16", None)
            if offload_moe
            else None
        )
        retained_experts = None
        if grouped_experts is not None and hasattr(
            cpu_library, "rvv_moe_uses_skl_swiglu"
        ):
            skl_experts = getattr(
                self.library, "rvv_pacc_moe_grouped_skl_experts_bf16", None
            )
            if skl_experts is not None:
                grouped_experts = skl_experts
                retained_experts = getattr(
                    self.library, "rvv_pacc_moe_grouped_retained_skl_bf16", None
                )
        self.moe_grouped_experts_callback = (
            ctypes.cast(grouped_experts, pointer)
            if grouped_experts is not None
            else None
        )
        self.moe_retained_experts_callback = (
            ctypes.cast(retained_experts, pointer)
            if retained_experts is not None
            else None
        )
        exact_w13 = (
            getattr(self.library, "rvv_pacc_moe_exact_w13_bf16", None)
            if offload_moe
            else None
        )
        self.moe_exact_w13_callback = (
            ctypes.cast(exact_w13, pointer) if exact_w13 is not None else None
        )
        self.min_w2_rows = 128 if os.environ.get("RVV_PACC_MOE_W2", "1") == "1" else 0
        self.w2_groups = ctypes.c_long()
        self.offload_shared_expert = (
            os.environ.get("RVV_PACC_SHARED_EXPERT", "1") == "1"
        )
        self.devices = pointer()
        status = self.library.rvv_pacc_open(ctypes.byref(self.devices))
        if status:
            raise RuntimeError(
                f"Unable to initialize the Qwen3.6 PACC backend ({status})"
            )
        self.calls = calls
        self.lock = Lock()
        self.page_size = huge_page_size()
        self.packed_x: torch.Tensor | None = None
        self._shared_input = local()
        self._packed_shared_input = None
        self.fp32: torch.Tensor | None = None

    def configure_w2_cache(self, layers: int, budget_mib: int) -> None:
        if not self.min_w2_rows or self.moe_experts_callback is None:
            raise ValueError("The PACC W2 cache requires PACC W2 expert offload")
        budget = budget_mib * 1024**2
        if not 0 < budget < 1 << (8 * ctypes.sizeof(ctypes.c_size_t)):
            raise ValueError("RVV_PACC_W2_CACHE_MIB must be a positive memory budget")
        configure = getattr(self.library, "rvv_pacc_configure_w2_cache", None)
        if configure is None:
            raise RuntimeError("The loaded PACC library has no W2 weight cache")
        configure.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        configure.restype = ctypes.c_int
        with self.lock:
            status = configure(self.devices, layers, budget)
        if status:
            raise RuntimeError(f"Unable to configure the PACC W2 cache ({status})")
        logger.info("PACC W2 weight cache enabled with a %d MiB budget", budget_mib)

    def close(self):
        with self.lock:
            if self.devices:
                self.library.rvv_pacc_close(self.devices)
                self.devices = ctypes.c_void_p()

    def supports_weight(self, n: int, k: int) -> bool:
        shape = (n, k)
        return (
            shape in self.projections
            or (self.offload_shared_expert and shape in self.shared_expert_projections)
            or (self.router_gemm is not None and shape == self.router_projection)
        )

    def prepare(self, weight: torch.Tensor) -> PACCProjectionWeight | None:
        n, k = weight.shape
        if not self.supports_weight(n, k):
            return None
        contiguous = weight.contiguous()
        packed = private_buffer(n * k, weight.dtype, self.page_size).view(n, k)
        if self.pack_paired is not None and (n, k) in self.paired_projections:
            status = self.pack_paired(contiguous.data_ptr(), packed.data_ptr(), k, n)
            if status:
                raise RuntimeError(f"PACC paired BF16 packing failed ({status})")
        else:
            self.library.rvv_pacc_pack_bf16(
                contiguous.data_ptr(), packed.data_ptr(), k, n
            )
        shared_paired = None
        packed_bytes = packed.nbytes
        if (
            self.gemm_shared_paired is not None
            and (n, k) in self.shared_expert_projections
        ):
            shared_paired = private_buffer(n * k, weight.dtype, self.page_size).view(
                n, k
            )
            status = self.pack_paired(
                contiguous.data_ptr(), shared_paired.data_ptr(), k, n
            )
            if status:
                raise RuntimeError(f"PACC shared BF16 packing failed ({status})")
            packed_bytes += shared_paired.nbytes
        key = "pacc_bf16_weight_bytes"
        self.calls[key] = self.calls.get(key, 0) + packed_bytes
        bounds = (
            self.router_bounds(contiguous.data_ptr())
            if (n, k) == self.router_projection
            else None
        )
        return PACCProjectionWeight(packed, bounds, shared_paired)

    def supports_rows(self, rows: int, n: int, k: int) -> bool:
        if (n, k) == self.router_projection:
            # Short batches use the fused CPU MoE path or the CPU projection.
            return rows >= 512
        if (n, k) in self.shared_expert_projections:
            return rows >= 128
        return rows >= self.min_rows

    @contextmanager
    def reuse_shared_input(self, hidden_states):
        # A token identifies this forward, even if a later call reuses its address.
        token = object()
        prior = getattr(self._shared_input, "scope", None)
        self._shared_input.scope = (token, hidden_states)
        try:
            yield
        finally:
            self._shared_input.scope = prior
            with self.lock:
                if self._packed_shared_input is token:
                    self._packed_shared_input = None

    def shared_input_token(self, x: torch.Tensor):
        scope = getattr(self._shared_input, "scope", None)
        if scope is not None:
            token, hidden_states = scope
            if (
                x.shape == hidden_states.shape
                and x.data_ptr() == hidden_states.data_ptr()
            ):
                return token
        return None

    def _packed_input(self, rows: int, columns: int) -> torch.Tensor:
        # A projection can overwrite data packed by the router.
        self._packed_shared_input = None
        elements = ((rows + 63) // 64) * 64 * columns
        if self.packed_x is None or self.packed_x.numel() < elements:
            self.packed_x = private_buffer(
                elements, torch.bfloat16, self.page_size
            ).zero_()
        return self.packed_x

    def run(self, x, weight: PACCProjectionWeight, out, m, k, n) -> bool:
        with self.lock:
            token = (
                self.shared_input_token(x)
                if weight.router_bounds is not None or weight.shared_paired is not None
                else None
            )
            reuse_input = token is not None and self._packed_shared_input is token
            packed = self._packed_input(m, k)
            args = (
                self.devices,
                x.data_ptr(),
                weight.tensor.data_ptr(),
                out.data_ptr(),
                packed.data_ptr(),
            )
            if weight.router_bounds is not None:
                status = self.router_gemm(*args, m, weight.router_bounds)
                if status:
                    return False
                self._packed_shared_input = token
                key = "pacc_bf16_router"
                self.calls[key] = self.calls.get(key, 0) + 1
                return True
            paired_shared = False
            if (
                self.gemm_shared_paired is not None
                and weight.shared_paired is not None
                and m >= 512
                and ((n, k) == (2048, 512) or reuse_input)
            ):
                status = self.gemm_shared_paired(
                    self.devices,
                    x.data_ptr(),
                    weight.shared_paired.data_ptr(),
                    out.data_ptr(),
                    packed.data_ptr(),
                    m,
                    k,
                    n,
                    reuse_input,
                )
                paired_shared = status == 0
                if paired_shared:
                    key = "pacc_shared_expert_paired"
                    self.calls[key] = self.calls.get(key, 0) + 1
                    if reuse_input:
                        key = "pacc_shared_expert_input_reuse"
                        self.calls[key] = self.calls.get(key, 0) + 1
            if (
                not paired_shared
                and self.gemm_paired is not None
                and (n, k) in self.paired_projections
            ):
                status = self.gemm_paired(*args, m, k, n)
                if status:
                    raise RuntimeError(f"PACC paired BF16 projection failed ({status})")
            elif not paired_shared:
                fp32_elements = m * n
                if self.fp32 is None or self.fp32.numel() < fp32_elements:
                    self.fp32 = private_buffer(
                        fp32_elements, torch.float32, self.page_size
                    ).zero_()
                self.library.rvv_pacc_gemm_bf16(*args, self.fp32.data_ptr(), m, k, n)
            key = "pacc_bf16_gemm"
            if not self.calls.get(key):
                logger.info("First PACC BF16 projection ran at M=%d K=%d N=%d", m, k, n)
            self.calls[key] = self.calls.get(key, 0) + 1
            if (n, k) in self.shared_expert_projections:
                shared = "pacc_shared_expert_gemm"
                self.calls[shared] = self.calls.get(shared, 0) + 1
            return True

    def run_shared_gate_up(
        self, x: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor | None:
        rows = x.size(0)
        out = x.new_empty((rows, 1024))
        with self.lock:
            gemm = self.gemm_shared_paired
            if not self.devices or gemm is None:
                return None
            packed = self._packed_input(rows, 2048)
            if gemm(
                self.devices,
                x.data_ptr(),
                weight.data_ptr(),
                out.data_ptr(),
                packed.data_ptr(),
                rows,
                2048,
                1024,
                False,
            ):
                return None
            for name in (
                "pacc_bf16_gemm",
                "pacc_shared_expert_gemm",
                "pacc_shared_expert_paired",
            ):
                self.calls[name] = self.calls.get(name, 0) + 1
        return out

    def run_shared_swiglu(
        self, gate_up: torch.Tensor, weight: torch.Tensor, silu: torch.Tensor
    ) -> torch.Tensor | None:
        if (
            gate_up.ndim != 2
            or gate_up.size(0) == 0
            or gate_up.size(1) != 1024
            or gate_up.device.type != "cpu"
            or gate_up.dtype != torch.bfloat16
            or not gate_up.is_contiguous()
        ):
            return None
        rows = gate_up.size(0)
        out = gate_up.new_empty((rows, 2048))
        with self.lock:
            gemm = self.gemm_shared_swiglu
            if not self.devices or gemm is None:
                return None
            packed = self._packed_input(rows, 512)
            if gemm(
                self.devices,
                gate_up.data_ptr(),
                weight.data_ptr(),
                out.data_ptr(),
                packed.data_ptr(),
                silu.data_ptr(),
                rows,
            ):
                return None
            for name in (
                "pacc_bf16_gemm",
                "pacc_shared_expert_gemm",
                "pacc_shared_expert_paired",
                "pacc_shared_expert_swiglu",
            ):
                self.calls[name] = self.calls.get(name, 0) + 1
        return out

    def run_gdn_recurrent(self, host_tail, *args, strided=False, checkpoints=False):
        if checkpoints:
            run = self.gdn_recurrent_checkpoints
        else:
            run = self.gdn_recurrent_strided if strided else self.gdn_recurrent
        with self.lock:
            if not self.devices or run is None:
                return False
            if not run(self.devices, host_tail, *args):
                return False
            name = "pacc_gdn_recurrent"
            self.calls[name] = self.calls.get(name, 0) + 1
            return True

    def run_moe(
        self,
        prefill,
        experts_prefill,
        arguments,
        *,
        grouped_output=False,
        w13_bounds=None,
    ):
        with self.lock:
            if w13_bounds is not None and experts_prefill is None:
                groups = prefill(
                    *arguments, self.moe_exact_w13_callback, self.devices, w13_bounds
                )
            elif experts_prefill is None:
                groups = prefill(*arguments, self.moe_callback, self.devices)
            else:
                callback = (
                    self.moe_grouped_experts_callback
                    if grouped_output
                    else self.moe_experts_callback
                )
                callbacks = (callback,)
                bounds_args = ()
                if w13_bounds is not None:
                    callbacks += (self.moe_exact_w13_callback,)
                    bounds_args = (w13_bounds,)
                groups = experts_prefill(
                    *arguments,
                    *callbacks,
                    self.devices,
                    self.min_w2_rows,
                    ctypes.byref(self.w2_groups),
                    *bounds_args,
                )
                w2 = self.w2_groups.value
                if w2:
                    key = "pacc_moe_w2_groups"
                    if not self.calls.get(key):
                        logger.info(
                            "PACC first MoE layer used FP32 W2 for %d experts", w2
                        )
                    self.calls[key] = self.calls.get(key, 0) + w2
            key = "pacc_moe_w13_groups"
            if groups and not self.calls.get(key):
                logger.info("PACC first MoE layer used W13 for %d experts", groups)
            self.calls[key] = self.calls.get(key, 0) + groups
