# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Load the RVV library and bind CPU linear and RMSNorm kernels."""

import ctypes
import platform
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from threading import local
from typing import TYPE_CHECKING
from unittest.mock import patch

import torch

from .rvv_memory import private_buffer

if TYPE_CHECKING:
    from .rvv_pacc_backend import PACCLinearBackend

_prefill_projection_scope = local()
_gated_norm_scope = local()


@contextmanager
def reuse_prefill_projection_output(projection, workspace):
    """Borrow output storage until the consuming layer's forward finishes."""
    previous = getattr(_prefill_projection_scope, "active", None)
    _prefill_projection_scope.active = (
        (projection, workspace) if previous is None else (None, None)
    )
    try:
        yield previous is None
    finally:
        _prefill_projection_scope.active = previous


@contextmanager
def normalize_gdn_output_inplace(output):
    """Allow the GDN layer to overwrite its private recurrence output."""
    previous = getattr(_gated_norm_scope, "output", None)
    _gated_norm_scope.output = output
    try:
        yield
    finally:
        _gated_norm_scope.output = previous


def load_library(path: Path) -> ctypes.CDLL:
    if platform.machine() != "riscv64":
        raise RuntimeError("The RVV library requires riscv64")
    isas = [
        line.strip().split("_")
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("isa") and ":" in line
    ]
    if not isas or not all("zvfbfwma" in isa for isa in isas):
        raise RuntimeError("The RVV library requires Zvfbfwma on all cores")
    library = ctypes.CDLL(str(path.resolve()))
    pointers = [ctypes.c_void_p] * 3
    dims = [ctypes.c_long] * 2
    for name in ("rvv_gemv_f32", "rvv_gemv_bf16"):
        op = getattr(library, name)
        op.restype = None
        op.argtypes = pointers + dims
    library.rvv_gemm_bf16.restype = None
    library.rvv_gemm_bf16.argtypes = pointers + [ctypes.c_long] + dims
    library.rvv_bf16_tile.restype = ctypes.c_long
    library.rvv_bf16_tile.argtypes = []
    library.rvv_pack_bf16.restype = None
    library.rvv_pack_bf16.argtypes = pointers[:2] + dims
    return library


def small_batch_limit(library: ctypes.CDLL) -> int:
    query = getattr(library, "rvv_small_batch_limit", None)
    if query is None:
        # Earlier builds with small-batch entry points accept up to four rows.
        return 4
    query.restype = ctypes.c_long
    query.argtypes = []
    return query()


class RVVLinear:
    def __init__(
        self,
        library: ctypes.CDLL,
        weight: torch.Tensor,
        *,
        packed: bool,
        pacc: "PACCLinearBackend | None" = None,
    ):
        supported_dtypes = (
            (torch.bfloat16,) if packed else (torch.bfloat16, torch.float32)
        )
        if weight.device.type != "cpu" or weight.dtype not in supported_dtypes:
            raise ValueError("Unsupported RVV weight dtype or device")
        self.n, self.k = weight.shape
        self.packed = packed
        weight = weight.contiguous()
        self.pacc = pacc
        self.pacc_weight = pacc.prepare(weight) if pacc is not None and packed else None
        if packed:
            tile = library.rvv_bf16_tile()
            self.weight = torch.empty(
                ((self.n + tile - 1) // tile, self.k, tile), dtype=weight.dtype
            )
            library.rvv_pack_bf16(
                weight.data_ptr(), self.weight.data_ptr(), self.k, self.n
            )
            self.op = library.rvv_gemm_bf16
        else:
            self.weight = weight
            self.op = (
                library.rvv_gemv_bf16
                if weight.dtype == torch.bfloat16
                else library.rvv_gemv_f32
            )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type != "cpu" or x.dtype != self.weight.dtype:
            raise ValueError("RVV inputs and weights must have the same CPU dtype")
        if x.shape[-1] != self.k:
            raise ValueError(
                "RVV input size must match the weight's reduction dimension"
            )
        x = x.contiguous()
        m = x.numel() // self.k
        shape = (*x.shape[:-1], self.n)
        scope = (
            getattr(_prefill_projection_scope, "active", None)
            if self.packed and x.ndim == 2 and m >= 512
            else None
        )
        if scope is not None and scope[0] is self:
            workspace = scope[1]
            buffer = getattr(workspace, "output", None)
            if buffer is None or buffer.size(0) < m or buffer.size(1) != self.n:
                if self.pacc is not None and self.pacc_weight is not None:
                    buffer = private_buffer(
                        m * self.n, x.dtype, self.pacc.page_size
                    ).view(shape)
                else:
                    buffer = torch.empty(shape, dtype=x.dtype, device=x.device)
                workspace.output = buffer
            out = buffer[:m]
        else:
            out = torch.empty(shape, dtype=x.dtype, device=x.device)
        if (
            self.pacc is not None
            and self.pacc_weight is not None
            and self.pacc.supports_rows(m, self.n, self.k)
            and self.pacc.run(x, self.pacc_weight, out, m, self.k, self.n)
        ):
            return out
        ptrs = (x.data_ptr(), self.weight.data_ptr(), out.data_ptr())
        if self.packed:
            self.op(*ptrs, m, self.k, self.n)
        else:
            if m != 1:
                raise ValueError("The RVV GEMV path expects exactly one activation row")
            self.op(*ptrs, self.k, self.n)
        return out


def model_dispatch(
    library: ctypes.CDLL,
    calls: dict[str, int],
    *,
    bf16_gemv: bool = False,
    lm_head_codec: bool = False,
    pacc: "PACCLinearBackend | None" = None,
):
    from vllm.model_executor.layers import utils

    dispatch_default = utils.dispatch_cpu_unquantized_gemm
    prepare_head = None
    if lm_head_codec:
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

        from .rvv_moe_codec import bind_lm_head_codec

        prepare_head = bind_lm_head_codec(library, calls)

    def dispatch(layer, remove_weight):
        weight = layer.weight
        if (
            weight.is_meta
            or weight.ndim != 2
            or getattr(layer, "bias", None) is not None
            or weight.dtype
            not in (
                torch.float32,
                torch.bfloat16,
            )
        ):
            dispatch_default(layer, remove_weight)
            return

        packed = weight.dtype == torch.bfloat16
        decode = (
            RVVLinear(library, weight, packed=False) if packed and bf16_gemv else None
        )

        def make_packed():
            return RVVLinear(library, weight, packed=packed, pacc=pacc)

        compressed_head = None
        if (
            prepare_head is not None
            and decode is not None
            and isinstance(layer, ParallelLMHead)
        ):
            compressed_head, rvv = prepare_head(
                decode,
                make_packed,
                direct=pacc is None or not pacc.supports_weight(decode.n, decode.k),
            )
        else:
            rvv = make_packed()
        baseline = None
        # Keep the original embedding layout when remove_weight is false.
        # Packed BF16 GEMM also handles multi-row LM-head calls.
        if packed and remove_weight:
            layer.weight = torch.nn.Parameter(
                torch.empty(0, dtype=weight.dtype), requires_grad=False
            )
        elif not packed:
            dispatch_default(layer, remove_weight)
            baseline = layer.cpu_linear

        def linear(x, weight, bias):
            if baseline is not None and x.numel() != rvv.k:
                return baseline(x, weight, bias)
            assert bias is None
            if compressed_head is not None:
                result = compressed_head(x)
                if result is not None:
                    return result
            op = (
                decode
                if decode is not None and (rvv is None or x.numel() == decode.k)
                else rvv
            )
            key = "rvv_gemm" if packed else "rvv_gemv"
            if decode is not None and op is decode:
                key = "rvv_bf16_gemv"
            calls[key] = calls.get(key, 0) + 1
            scope = (
                torch.profiler.record_function(f"vllm.cpu.{key}")
                if torch.autograd._profiler_enabled()
                else nullcontext()
            )
            with scope:
                return op(x)

        linear.rvv_decode = decode
        linear.rvv_packed = rvv if packed else None
        layer.cpu_linear = linear

    return patch.object(utils, "dispatch_cpu_unquantized_gemm", dispatch)


def bind_rms_norm(library: ctypes.CDLL):
    norm = library.rvv_rms_norm_bf16
    norm.restype = None
    norm.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_long] * 2 + [ctypes.c_float]
    return norm


@contextmanager
def rms_norm_dispatch(library: ctypes.CDLL, calls: dict[str, int]):
    from vllm.model_executor.layers.layernorm import RMSNorm

    forward_default = RMSNorm.forward_cpu
    norm = bind_rms_norm(library)

    def forward(layer, x, residual=None):
        pass_weight = layer.pass_weight if residual is None else layer.pass_weight_add
        weight = layer.weight if pass_weight else None
        if (
            x.dtype != torch.bfloat16
            or x.shape[-1] == 0
            or layer.variance_size_override is not None
            or (weight is not None and weight.dtype != x.dtype)
            or (
                residual is not None
                and (residual.dtype != x.dtype or residual.shape != x.shape)
            )
        ):
            return forward_default(layer, x, residual)

        calls["rvv_rms_norm"] = calls.get("rvv_rms_norm", 0) + 1
        x = x.contiguous()
        out = torch.empty_like(x)
        weight = weight.contiguous() if weight is not None else None
        residual = residual.contiguous() if residual is not None else None
        residual_out = torch.empty_like(x) if residual is not None else None
        width = x.shape[-1]
        norm(
            x.data_ptr(),
            residual.data_ptr() if residual is not None else None,
            weight.data_ptr() if weight is not None else None,
            out.data_ptr(),
            residual_out.data_ptr() if residual_out is not None else None,
            x.numel() // width,
            width,
            layer.variance_epsilon,
        )
        return out if residual_out is None else (out, residual_out)

    with ExitStack() as stack:
        stack.enter_context(patch.object(RMSNorm, "forward_cpu", forward))
        if hasattr(library, "rvv_gemma_rms_norm_bf16"):
            stack.enter_context(gemma_norm_dispatch(library, calls))
        if hasattr(library, "rvv_rms_norm_gated_bf16"):
            stack.enter_context(gated_norm_dispatch(library, calls))
        yield


def _norm_scope(calls: dict[str, int], name: str):
    calls[name] = calls.get(name, 0) + 1
    if torch.autograd._profiler_enabled():
        return torch.profiler.record_function(f"vllm.cpu.{name}")
    return nullcontext()


def gemma_norm_dispatch(library: ctypes.CDLL, calls: dict[str, int]):
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    baseline = GemmaRMSNorm.forward_cpu
    op = library.rvv_gemma_rms_norm_bf16
    op.restype = None
    op.argtypes = (
        [ctypes.c_void_p] * 5
        + [ctypes.c_long] * 2
        + [
            ctypes.c_float,
            ctypes.c_long,
        ]
    )

    def forward(layer, x, residual=None):
        if (
            x.dtype != torch.bfloat16
            or x.shape[-1] == 0
            or layer.weight.numel() != x.shape[-1]
            or layer.weight.dtype not in (torch.bfloat16, torch.float32)
            or (
                residual is not None
                and (residual.dtype != x.dtype or residual.shape != x.shape)
            )
        ):
            return baseline(layer, x, residual)
        x = x.contiguous()
        out = torch.empty_like(x)
        weight = layer.weight.contiguous()
        residual = residual.contiguous() if residual is not None else None
        residual_out = torch.empty_like(x) if residual is not None else None
        width = x.shape[-1]
        with _norm_scope(calls, "rvv_gemma_rms_norm"):
            op(
                x.data_ptr(),
                residual.data_ptr() if residual is not None else None,
                weight.data_ptr(),
                out.data_ptr(),
                residual_out.data_ptr() if residual_out is not None else None,
                x.numel() // width,
                width,
                layer.variance_epsilon,
                weight.dtype == torch.float32,
            )
        return out if residual_out is None else (out, residual_out)

    return patch.object(GemmaRMSNorm, "forward_cpu", forward)


def gated_norm_dispatch(library: ctypes.CDLL, calls: dict[str, int]):
    from vllm.model_executor.layers.layernorm import RMSNormGated

    baseline = RMSNormGated.forward_cpu
    op = library.rvv_rms_norm_gated_bf16
    op.restype = None
    op.argtypes = (
        [ctypes.c_void_p] * 4
        + [ctypes.c_long] * 2
        + [
            ctypes.c_float,
            ctypes.c_long,
        ]
    )
    silu_op = getattr(library, "rvv_gdn_rms_norm_silu_bf16", None)
    if silu_op is not None:
        silu_op.restype = None
        silu_op.argtypes = (
            [ctypes.c_void_p] * 5
            + [ctypes.c_long] * 4
            + [
                ctypes.c_float,
                ctypes.c_long,
            ]
        )
        bf16_bits = torch.arange(65536, dtype=torch.int32, device="cpu").to(torch.int16)
        silu_table = torch.nn.functional.silu(bf16_bits.view(torch.bfloat16).float())

    def forward(layer, x, z=None):
        if (
            x.dtype != torch.bfloat16
            or x.shape[-1] == 0
            or layer.weight.numel() != x.shape[-1]
            or layer.weight.dtype not in (torch.bfloat16, torch.float32)
            or not layer.norm_before_gate
            or layer.group_size is not None
            or z is None
            or z.shape != x.shape
            or layer.activation not in ("silu", "swish", "sigmoid")
        ):
            return baseline(layer, x, z)
        x = x.contiguous()
        weight = layer.weight.contiguous()
        width = x.shape[-1]
        with _norm_scope(calls, "rvv_gated_rms_norm"):
            if (
                silu_op is not None
                and layer.activation in ("silu", "swish")
                and x.device.type == z.device.type == weight.device.type == "cpu"
                and x.shape[1:] == (32, 128)
                and x.size(0) >= 512
                and z.dtype == torch.bfloat16
                and z.stride(0) >= 32 * 128
                and z.stride()[1:] == (128, 1)
            ):
                if x is getattr(_gated_norm_scope, "output", None):
                    out = x
                    count = "rvv_gdn_norm_inplace"
                    calls[count] = calls.get(count, 0) + 1
                else:
                    out = torch.empty_like(x)
                silu_op(
                    x.data_ptr(),
                    z.data_ptr(),
                    weight.data_ptr(),
                    silu_table.data_ptr(),
                    out.data_ptr(),
                    x.size(0),
                    x.size(1),
                    width,
                    z.stride(0),
                    layer.eps,
                    weight.dtype == torch.float32,
                )
                count = "rvv_gdn_silu_lookup"
                calls[count] = calls.get(count, 0) + 1
                return out
            out = torch.empty_like(x)
            activate = (
                torch.sigmoid
                if layer.activation == "sigmoid"
                else torch.nn.functional.silu
            )
            gate = activate(z.float()).contiguous()
            op(
                x.data_ptr(),
                gate.data_ptr(),
                weight.data_ptr(),
                out.data_ptr(),
                x.numel() // width,
                width,
                layer.eps,
                weight.dtype == torch.float32,
            )
        return out

    return patch.object(RMSNormGated, "forward_cpu", forward)
