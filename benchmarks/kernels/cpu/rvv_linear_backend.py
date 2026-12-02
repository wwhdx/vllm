# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Load the standalone RVV prototype for CPU benchmark runs."""

import ctypes
import platform
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch


def load_library(path: Path) -> ctypes.CDLL:
    if platform.machine() != "riscv64":
        raise RuntimeError("The RVV prototype requires riscv64")
    isas = [
        line.strip().split("_")
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("isa") and ":" in line
    ]
    if not isas or not all("zvfbfwma" in isa for isa in isas):
        raise RuntimeError("The RVV prototype requires Zvfbfwma on all cores")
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
    def __init__(self, library: ctypes.CDLL, weight: torch.Tensor, *, packed: bool):
        supported_dtypes = (
            (torch.bfloat16,) if packed else (torch.bfloat16, torch.float32)
        )
        if weight.device.type != "cpu" or weight.dtype not in supported_dtypes:
            raise ValueError("Unsupported RVV weight dtype or device")
        self.n, self.k = weight.shape
        self.packed = packed
        weight = weight.contiguous()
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
        out = torch.empty((*x.shape[:-1], self.n), dtype=x.dtype, device=x.device)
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
):
    from vllm.model_executor.layers import utils

    dispatch_default = utils.dispatch_cpu_unquantized_gemm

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
        rvv = RVVLinear(library, weight, packed=packed)
        decode = (
            RVVLinear(library, weight, packed=False) if packed and bf16_gemv else None
        )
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
            op = decode if decode is not None and x.numel() == rvv.k else rvv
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

    return patch.object(RMSNorm, "forward_cpu", forward)
