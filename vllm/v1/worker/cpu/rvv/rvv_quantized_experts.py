# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Load and run Qwen3.6 routed experts with group-wise integer weights."""

import ctypes
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from threading import local
from typing import TYPE_CHECKING
from unittest.mock import patch

import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

from .rvv_memory import huge_page_size, private_buffer
from .rvv_mmap_experts import _PARAMETERS, _expert_layer_index

if TYPE_CHECKING:
    from vllm.utils.rvv_qwen36 import ExpertQuantization

_GROUP_SIZE = 32


class QuantizedExperts:
    def __init__(
        self,
        library: ctypes.CDLL,
        mode: "ExpertQuantization",
        calls: dict[str, int],
    ) -> None:
        self.mode = mode
        self.calls = calls
        self.dtype = torch.int8 if mode == "q8" else torch.uint8
        self.values_per_byte = 1 if mode == "q8" else 2
        self.page_size = huge_page_size()
        self.workspace = local()
        try:
            self.encode = getattr(library, f"rvv_quantize_{mode}_bf16")
            self.forward = getattr(library, f"rvv_moe_{mode}_bf16")
        except AttributeError as exc:
            raise RuntimeError(
                f"Built-in RVV library lacks {mode} expert kernels"
            ) from exc
        self.encode.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_long] * 2
        self.encode.restype = ctypes.c_int
        self.forward.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_long] * 5
        self.forward.restype = ctypes.c_int

    def buffers(
        self, assignments: int, hidden: int, intermediate: int, experts: int
    ) -> tuple[torch.Tensor, ...]:
        sizes = (
            (assignments * intermediate, torch.float32),
            (assignments * hidden, torch.float32),
            (assignments, torch.int64),
            (experts + 1, torch.int64),
        )
        previous = getattr(self.workspace, "buffers", ())
        if not previous or any(
            tensor.numel() < size
            for tensor, (size, _) in zip(previous, sizes, strict=True)
        ):
            previous = tuple(
                torch.empty(size, dtype=dtype, device="cpu") for size, dtype in sizes
            )
            self.workspace.buffers = previous
        return previous

    @contextmanager
    def load_model(self, num_layers: int) -> Iterator[None]:
        get_method = RoutedExperts._get_quant_method
        load_weights = RoutedExperts.load_weights

        def select(layer, prefix, quant_config, moe_config):
            if _expert_layer_index(prefix) is None:
                return get_method(layer, prefix, quant_config, moe_config)
            return _QuantizedExpertMethod(moe_config, self)

        def load(layer, weights):
            method = layer.quant_method
            if isinstance(method, _QuantizedExpertMethod) and method.backend is self:
                yield from method.load_weights(layer, weights)
            else:
                yield from load_weights(layer, weights)

        with (
            patch.object(RoutedExperts, "_get_quant_method", select),
            patch.object(RoutedExperts, "load_weights", load),
        ):
            yield
        loaded = self.calls.get("rvv_quantized_expert_layers", 0)
        if loaded != num_layers:
            raise RuntimeError(
                f"RVV {self.mode} loaded {loaded} of {num_layers} layers"
            )


class _QuantizedExpertMethod(FusedMoEMethodBase):
    def __init__(self, moe, backend: QuantizedExperts) -> None:
        super().__init__(moe)
        self.backend = backend
        self.loaded: set[str] = set()

    @property
    def topk_indices_dtype(self) -> torch.dtype:
        return torch.int32

    def get_fused_moe_quant_config(self, layer):
        # The router and runner still consume unquantized activations.
        return FUSED_MOE_UNQUANTIZED_CONFIG

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ) -> None:
        if (
            (num_experts, hidden_size, intermediate_size_per_partition)
            != (256, 2048, 512)
            or params_dtype != torch.bfloat16
            or self.moe.has_bias
            or layer.activation != MoEActivation.SILU
            or layer.apply_router_weight_on_input
            or layer.is_fused_checkpoint_transposed
            or layer.expert_map is not None
        ):
            raise ValueError(f"Unsupported RVV quantized experts in {layer.layer_name}")
        backend = self.backend
        for param, (experts, rows, k) in _PARAMETERS.values():
            codes = private_buffer(
                experts * rows * k // backend.values_per_byte,
                backend.dtype,
                backend.page_size,
            ).view(experts, rows, k // backend.values_per_byte)
            scales = private_buffer(
                experts * rows * k // _GROUP_SIZE, torch.float32, backend.page_size
            ).view(experts, rows, k // _GROUP_SIZE)
            layer.register_parameter(
                param, torch.nn.Parameter(codes, requires_grad=False)
            )
            layer.register_buffer(f"{param}_scale", scales)

    def load_weights(
        self, layer: RoutedExperts, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterator[str]:
        for name, tensor in weights:
            expected = _PARAMETERS.get(name.removesuffix(".weight"))
            if expected is None:
                raise ValueError(
                    f"Expected fused BF16 experts in {layer.layer_name}, got {name}"
                )
            param, shape = expected
            if (
                param in self.loaded
                or tensor.shape != shape
                or tensor.dtype != torch.bfloat16
                or tensor.device.type != "cpu"
                or not tensor.is_contiguous()
            ):
                raise ValueError(
                    f"Invalid BF16 checkpoint tensor {layer.layer_name}.{name}"
                )
            codes = getattr(layer, param)
            scales = getattr(layer, f"{param}_scale")
            if not self.backend.encode(
                tensor.data_ptr(),
                codes.data_ptr(),
                scales.data_ptr(),
                shape[0] * shape[1],
                shape[2],
            ):
                raise ValueError(
                    f"RVV quantization failed for {layer.layer_name}.{name}"
                )
            self.loaded.add(param)
            self.backend.calls["rvv_quantized_expert_bytes"] = (
                self.backend.calls.get("rvv_quantized_expert_bytes", 0)
                + codes.nbytes
                + scales.nbytes
            )
            yield param

    def process_weights_after_loading(self, layer) -> None:
        if len(self.loaded) != len(_PARAMETERS):
            raise ValueError(f"Missing BF16 expert weights for {layer.layer_name}")
        calls = self.backend.calls
        key = "rvv_quantized_expert_layers"
        calls[key] = calls.get(key, 0) + 1

    def apply(
        self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
    ) -> torch.Tensor:
        hidden = self.moe.hidden_dim
        intermediate = self.moe.intermediate_size_per_partition
        experts = self.moe.num_local_experts
        topk = self.moe.experts_per_token
        if x.ndim != 2 or x.size(1) != hidden or x.dtype != torch.bfloat16:
            raise ValueError(f"Invalid activation for {layer.layer_name}")
        tokens = x.size(0)
        if not (
            x.device.type == topk_ids.device.type == topk_weights.device.type == "cpu"
            and topk_ids.shape == topk_weights.shape == (tokens, topk)
        ):
            raise ValueError(f"Invalid routing input for {layer.layer_name}")
        if not tokens:
            return torch.empty_like(x)

        x = x.contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        weights = topk_weights.to(torch.float32).contiguous()
        output = torch.empty_like(x)
        workspace = self.backend.buffers(tokens * topk, hidden, intermediate, experts)
        if not self.backend.forward(
            x.data_ptr(),
            layer.w13_weight.data_ptr(),
            layer.w13_weight_scale.data_ptr(),
            layer.w2_weight.data_ptr(),
            layer.w2_weight_scale.data_ptr(),
            ids.data_ptr(),
            weights.data_ptr(),
            output.data_ptr(),
            *(tensor.data_ptr() for tensor in workspace),
            tokens,
            hidden,
            intermediate,
            topk,
            experts,
        ):
            raise RuntimeError(f"RVV {self.backend.mode} failed in {layer.layer_name}")
        key = f"rvv_moe_{self.backend.mode}_bf16"
        self.backend.calls[key] = self.backend.calls.get(key, 0) + 1
        return output
