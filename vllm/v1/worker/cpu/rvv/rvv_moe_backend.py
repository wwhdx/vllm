# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Bind the RVV MoE expert and routing kernels."""

import ctypes
from contextlib import ExitStack, contextmanager, nullcontext
from functools import cache, partial
from pathlib import Path
from threading import local
from typing import TYPE_CHECKING
from unittest.mock import patch

import torch

from .rvv_linear_backend import small_batch_limit

if TYPE_CHECKING:
    from .rvv_pacc_backend import PACCLinearBackend


class _PACCMoEWorkspace(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_void_p),
        ("exact_w13", ctypes.c_void_p),
        ("bounds", ctypes.c_void_p),
        ("gate_up", ctypes.c_void_p),
        ("act", ctypes.c_void_p),
        ("expert_output", ctypes.c_void_p),
        ("packed_x", ctypes.c_void_p),
        ("w13_groups", ctypes.c_long),
    ]


def bind_moe(library: ctypes.CDLL, *, paired: bool = False):
    op = library.rvv_moe_paired_bf16 if paired else library.rvv_moe_bf16
    op.restype = None
    op.argtypes = [ctypes.c_void_p] * (10 if paired else 8) + [ctypes.c_long] * 4
    return op


@contextmanager
def moe_dispatch(
    library: ctypes.CDLL,
    calls: dict[str, int],
    *,
    packed_prefill: bool = False,
    codec=None,
    pacc: "PACCLinearBackend | None" = None,
):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import cpu_moe

    op = bind_moe(library)
    paired_op = (
        bind_moe(library, paired=True)
        if hasattr(library, "rvv_moe_paired_bf16")
        else None
    )
    baseline = cpu_moe._python_unquantized_moe
    packed_op = None
    packed_activation_op = None
    sort_routes = None
    packed_weights = {}
    exact_w13_bounds = {}
    packed_workspace = local()
    pacc_prefill = None
    pacc_experts_prefill = None
    pacc_grouped_output = False
    pacc_tile_codec = False
    pacc_exact_w13 = None
    raw_exact_w13 = None
    pacc_mixed_w13 = None
    pack_w13_with_bounds = None
    if pacc is not None and pacc.moe_callback is not None:
        if not packed_prefill or codec is None or not codec.compact_down:
            raise ValueError("PACC MoE requires the packed down-weight codec")
        pacc_prefill = library.rvv_moe_packed_down_codec_pacc_bf16
        pacc_prefill.argtypes = (
            [ctypes.c_void_p] * 12 + [ctypes.c_long] * 4 + [ctypes.c_void_p] * 2
        )
        pacc_prefill.restype = ctypes.c_long
        if pacc.moe_exact_w13_callback is not None:
            exact_prefill = getattr(
                library, "rvv_moe_packed_down_codec_pacc_exact_w13_bf16", None
            )
            pack_with_bounds = getattr(
                library, "rvv_pack_expert_w13_with_bounds_bf16", None
            )
            if exact_prefill is not None and pack_with_bounds is not None:
                pacc_exact_w13 = exact_prefill
                pacc_exact_w13.argtypes = pacc_prefill.argtypes + [ctypes.c_void_p]
                pacc_exact_w13.restype = ctypes.c_long
                raw_exact_w13 = getattr(
                    library, "rvv_moe_packed_raw_pacc_exact_w13_bf16", None
                )
                if raw_exact_w13 is not None:
                    raw_exact_w13.argtypes = pacc_exact_w13.argtypes
                    raw_exact_w13.restype = ctypes.c_long
                pack_w13_with_bounds = pack_with_bounds
                pack_w13_with_bounds.argtypes = (
                    [ctypes.c_void_p] * 2 + [ctypes.c_long, ctypes.c_void_p]
                )
                pack_w13_with_bounds.restype = None
        if pacc.moe_experts_callback is not None:
            pacc_experts_prefill = getattr(
                library, "rvv_moe_packed_down_codec_pacc_experts_bf16", None
            )
            if pacc.moe_grouped_experts_callback is not None:
                grouped_prefill = getattr(
                    library, "rvv_moe_packed_down_codec_pacc_grouped_experts_bf16", None
                )
                if grouped_prefill is not None:
                    tile_prefill = (
                        getattr(
                            library,
                            "rvv_moe_packed_tile_codec_pacc_grouped_experts_bf16",
                            None,
                        )
                        if codec.compact_gate
                        else None
                    )
                    pacc_experts_prefill = tile_prefill or grouped_prefill
                    pacc_grouped_output = True
                    pacc_tile_codec = tile_prefill is not None
            if pacc_experts_prefill is not None:
                pacc_experts_prefill.argtypes = pacc_prefill.argtypes + [
                    ctypes.c_long,
                    ctypes.POINTER(ctypes.c_long),
                ]
                pacc_experts_prefill.restype = ctypes.c_long
                if pacc_tile_codec and pacc_exact_w13 is not None:
                    pacc_mixed_w13 = getattr(
                        library, "rvv_moe_packed_tile_codec_pacc_mixed_experts_bf16", None
                    )
                    if pacc_mixed_w13 is not None:
                        pacc_mixed_w13.argtypes = (
                            [ctypes.c_void_p] * 12 + [ctypes.c_long] * 4
                            + [ctypes.c_void_p] * 3
                            + [ctypes.c_long, ctypes.POINTER(ctypes.c_long), ctypes.c_void_p]
                        )
                        pacc_mixed_w13.restype = ctypes.c_long
    if packed_prefill:
        packed_op = library.rvv_moe_packed_bf16
        packed_op.restype = None
        packed_op.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_long] * 4
        sort_routes = getattr(library, "rvv_moe_sort_routes", None)
        if sort_routes is not None:
            sort_routes.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_long] * 2
            sort_routes.restype = ctypes.c_int
        packed_activation_op = getattr(library, "rvv_moe_packed_activations_bf16", None)
        if packed_activation_op is not None:
            packed_activation_op.restype = None
            packed_activation_op.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_long] * 4
        pack = library.rvv_pack_expert_weights_bf16
        pack.restype = None
        pack.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_long] * 3
        tile = library.rvv_bf16_tile()
    fused_op = None
    if pacc_exact_w13 is not None and packed_activation_op is not None:
        fused_op = getattr(library, "rvv_moe_batch_layer_pacc_w13_bf16", None)
        if fused_op is not None:
            fused_op.argtypes = (
                codec.batch.argtypes + [ctypes.POINTER(_PACCMoEWorkspace)]
            )
            fused_op.restype = ctypes.c_int
    retained_op = retained_bounds_op = None
    if (
        pacc_tile_codec
        and pacc.min_w2_rows == 128
        and pacc.moe_retained_experts_callback is not None
    ):
        retained_op = getattr(library, "rvv_moe_packed_retained_bf16", None)
        if retained_op is not None:
            retained_op.argtypes = (
                [ctypes.c_void_p] * 12 + [ctypes.c_long] * 4 + [ctypes.c_void_p] * 3
                + [ctypes.POINTER(ctypes.c_long)]
            )
            retained_op.restype = ctypes.c_long
            retained_bounds_op = getattr(
                library, "rvv_moe_packed_retained_bounds_bf16", None
            )
            if retained_bounds_op is not None:
                retained_bounds_op.argtypes = (
                    retained_op.argtypes[:-1]
                    + [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
                )
                retained_bounds_op.restype = ctypes.c_long
    default_prepare = cpu_moe.CPUUnquantizedExperts.process_weights_after_loading

    def prepare(experts, layer):
        config = experts.moe_config
        shapes = ((256, 1024, 2048), (256, 2048, 512))
        experts._cpu_reference = (
            (config.tp_size, config.dp_size, config.ep_size, config.pcp_size)
            == (1, 1, 1, 1)
            and layer.activation is MoEActivation.SILU
            and layer.expert_map is None
            and experts.w1_bias is None
            and experts.w2_bias is None
            and all(
                weight.device.type == "cpu"
                and weight.dtype == torch.bfloat16
                and weight.shape == shape
                and weight.is_contiguous()
                for weight, shape in zip(
                    (layer.w13_weight, layer.w2_weight), shapes, strict=True
                )
            )
        )
        default_prepare(experts, layer)
        if not packed_prefill or not experts._cpu_reference:
            return

        w1, w2 = layer.w13_weight, layer.w2_weight
        key = w1.data_ptr(), w2.data_ptr()
        packed = []
        for weight in (w1, w2):
            num_experts, n, k = weight.shape
            dst = torch.empty(
                (num_experts, (n + tile - 1) // tile, k, tile),
                dtype=weight.dtype,
                device=weight.device,
            )
            if weight is w1 and tile == 16 and pack_w13_with_bounds is not None:
                bounds = torch.empty((num_experts, 2, n), dtype=torch.uint8)
                pack_w13_with_bounds(
                    weight.data_ptr(), dst.data_ptr(), num_experts, bounds.data_ptr()
                )
                exact_w13_bounds[key] = bounds
            else:
                pack(weight.data_ptr(), dst.data_ptr(), num_experts, k, n)
            packed.append(dst)
        layout = packed[0], packed[1]
        packed_weights[key] = (
            codec.attach_packed(*key, layout) if codec is not None else layout
        )
        calls["rvv_moe_packed_layers"] = len(packed_weights)

    def packed_buffers(m, hidden, intermediate, topk):
        # The synchronous kernel owns these temporary arrays until
        # it returns. Reuse them across layers to avoid faulting in
        # every page during the expert's strided writes.
        assignments = m * topk
        sizes_and_dtypes = (
            (assignments * 2 * intermediate, torch.float32),
            (assignments * intermediate, torch.float32),
            (assignments * hidden, torch.float32),
            (assignments + 1, torch.int64),
        )
        if packed_activation_op is not None:
            sizes_and_dtypes += ((m * hidden, torch.bfloat16),)
        if sort_routes is not None:
            sizes_and_dtypes += ((assignments, torch.int64),)
        buffers = getattr(packed_workspace, "buffers", None)
        if buffers is None or any(
            buf.numel() < size
            for buf, (size, _) in zip(buffers, sizes_and_dtypes, strict=True)
        ):
            buffers = tuple(
                torch.empty(size, dtype=dtype)
                for size, dtype in sizes_and_dtypes
            )
            packed_workspace.buffers = buffers
            key = "rvv_moe_packed_workspace_allocations"
            calls[key] = calls.get(key, 0) + 1
        return buffers

    def fused_prefill(arguments, weight_key, batch):
        bounds = exact_w13_bounds.get(weight_key)
        if bounds is None:
            return False
        gate_up, act, expert_output, _, packed_x, *_ = packed_buffers(batch, 2048, 512, 8)
        with pacc.lock:
            if not pacc.devices:
                return False
            workspace = _PACCMoEWorkspace(
                pacc.devices,
                pacc.moe_exact_w13_callback,
                bounds.data_ptr(),
                gate_up.data_ptr(),
                act.data_ptr(),
                expert_output.data_ptr(),
                packed_x.data_ptr(),
            )
            routed = fused_op(*arguments, ctypes.byref(workspace))
        if workspace.w13_groups:
            key = "pacc_moe_w13_groups"
            calls[key] = calls.get(key, 0) + workspace.w13_groups
        return bool(routed)

    def retained_routed(routed, inputs, ids, weights, device_experts):
        weight_key = routed.w13_weight.data_ptr(), routed.w2_weight.data_ptr()
        packed = packed_weights.get(weight_key)
        matrices = codec.weights(*weight_key)
        if packed is None or packed[1] is not None or matrices is None:
            return None

        rows = inputs.size(0)
        order = ids.flatten().argsort(stable=True)
        gate, act, output, offsets, packed_x, *_ = packed_buffers(rows, 2048, 512, 8)
        result = torch.empty_like(inputs)
        bounded = device_experts is None
        experts = ids.unique().long()
        expected = experts.numel() if bounded else int(device_experts[experts].sum())
        w2_groups = ctypes.c_long()
        with pacc.lock:
            if not pacc.devices:
                return None
            args = (
                inputs.data_ptr(), packed[0].data_ptr(), matrices, ids.data_ptr(),
                weights.data_ptr(), result.data_ptr(), gate.data_ptr(), act.data_ptr(),
                output.data_ptr(), order.data_ptr(), offsets.data_ptr(),
                packed_x.data_ptr(), rows, 2048, 512, 8,
                pacc.moe_retained_experts_callback, pacc.devices,
            )
            if bounded:
                upper = torch.empty_like(result)
                device_output = getattr(packed_workspace, "device_output", None)
                if device_output is None:
                    device_output = torch.empty(8 * 8 * 2048, dtype=torch.float32)
                    packed_workspace.device_output = device_output
                groups = retained_bounds_op(
                    *args, upper.data_ptr(), device_output.data_ptr(),
                    ctypes.byref(w2_groups),
                )
            else:
                groups = retained_op(
                    *args, device_experts.data_ptr(), ctypes.byref(w2_groups)
                )
        if groups != expected or w2_groups.value != expected:
            return None
        for key in ("pacc_moe_w13_groups", "pacc_moe_w2_groups", "pacc_final_moe_w2_groups"):
            calls[key] = calls.get(key, 0) + groups
        return (result, upper) if bounded else result

    def dispatch(
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        apply_router_weight_on_input,
    ):
        if (
            activation is not MoEActivation.SILU
            or any(
                tensor.device.type != "cpu" or tensor.dtype != torch.bfloat16
                for tensor in (output, hidden_states, w1, w2)
            )
            or not all(tensor.is_contiguous() for tensor in (output, w1, w2))
            or topk_ids.numel() == 0
            or int(topk_ids.min()) < 0
            or int(topk_ids.max()) >= w1.size(0)
        ):
            return baseline(
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                apply_router_weight_on_input,
            )

        m, hidden = hidden_states.shape
        intermediate = w2.size(-1)
        topk = topk_ids.size(1)
        inputs = hidden_states.contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        weights = topk_weights.to(torch.float32).contiguous()
        if apply_router_weight_on_input:
            weights = torch.ones_like(weights)
        calls["rvv_moe"] = calls.get("rvv_moe", 0) + 1
        scope = (
            torch.profiler.record_function("vllm.cpu.rvv_moe")
            if torch.autograd._profiler_enabled()
            else nullcontext()
        )
        with scope:
            weight_key = w1.data_ptr(), w2.data_ptr()
            packed = (
                packed_weights.get(weight_key)
                if packed_op is not None and m >= 128
                else None
            )
            if packed is not None:
                assignments = m * topk
                buffers = packed_buffers(m, hidden, intermediate, topk)
                gate_up, act, expert_output, offsets = buffers[:4]
                extra_buffers = buffers[4:]
                sorted_rows = None
                if sort_routes is not None:
                    order = extra_buffers[-1]
                    extra_buffers = extra_buffers[:-1]
                    # Stable counting avoids the full sort of prefill's routes.
                    if sort_routes(
                        ids.data_ptr(), order.data_ptr(), assignments, w1.size(0)
                    ):
                        sorted_rows = order
                if sorted_rows is None:
                    sorted_rows = ids.flatten().argsort(stable=True)
                calls["rvv_moe_packed"] = calls.get("rvv_moe_packed", 0) + 1
                gate, down_weight = packed
                use_pacc = (
                    pacc is not None
                    and pacc_prefill is not None
                    and down_weight is None
                    and m >= 512
                )
                bounds = (
                    exact_w13_bounds.get(weight_key)
                    if pacc_exact_w13 is not None
                    and down_weight is None
                    and 385 <= m < 512
                    else None
                )
                if down_weight is None:
                    prefill_op = codec.prefill
                    down_pointer = (
                        codec.weights(*weight_key)
                        if use_pacc and pacc_tile_codec
                        else codec.down_tiles(*weight_key)
                    )
                else:
                    prefill_op = packed_activation_op or packed_op
                    down_pointer = down_weight.data_ptr()
                arguments = (
                    inputs.data_ptr(),
                    gate.data_ptr(),
                    down_pointer,
                    ids.data_ptr(),
                    weights.data_ptr(),
                    output.data_ptr(),
                    gate_up.data_ptr(),
                    act.data_ptr(),
                    expert_output.data_ptr(),
                    sorted_rows.data_ptr(),
                    offsets.data_ptr(),
                    *(buffer.data_ptr() for buffer in extra_buffers),
                    m,
                    hidden,
                    intermediate,
                    topk,
                )
                if (
                    down_weight is not None
                    and raw_exact_w13 is not None
                    and pacc is not None
                    and 512 <= m <= 1024
                    and weight_key in exact_w13_bounds
                ):
                    pacc.run_moe(
                        raw_exact_w13,
                        None,
                        arguments,
                        w13_bounds=exact_w13_bounds[weight_key].data_ptr(),
                    )
                elif bounds is not None:
                    pacc.run_moe(
                        pacc_exact_w13, None, arguments, w13_bounds=bounds.data_ptr()
                    )
                elif use_pacc:
                    mixed_bounds = (
                        exact_w13_bounds.get(weight_key) if pacc_mixed_w13 is not None else None
                    )
                    pacc.run_moe(
                        pacc_prefill,
                        pacc_mixed_w13 if mixed_bounds is not None else pacc_experts_prefill,
                        arguments,
                        grouped_output=pacc_grouped_output,
                        w13_bounds=mixed_bounds.data_ptr() if mixed_bounds is not None else None,
                    )
                else:
                    prefill_op(*arguments)
                return
            act = torch.empty((m, topk, intermediate), dtype=torch.float32)
            expert_output = torch.empty((m, topk, hidden), dtype=torch.float32)
            pointers = (
                inputs.data_ptr(),
                w1.data_ptr(),
                w2.data_ptr(),
                ids.data_ptr(),
                weights.data_ptr(),
                output.data_ptr(),
                act.data_ptr(),
                expert_output.data_ptr(),
            )
            shape = (m, hidden, intermediate, topk)
            encoded = (
                codec.weights(*weight_key)
                if codec is not None and m <= codec.max_batch
                else None
            )
            if encoded is not None or (m > 1 and paired_op is not None):
                sorted_rows = ids.flatten().argsort(stable=True)
                pairs = torch.empty((ids.numel(), 2), dtype=torch.int64)
                args = (*pointers, sorted_rows.data_ptr(), pairs.data_ptr(), *shape)
                if encoded is not None and codec.paired(*args, encoded):
                    calls["rvv_moe_codec"] = calls.get("rvv_moe_codec", 0) + 1
                    return
                if m > 1 and paired_op is not None:
                    paired_op(*args)
                    return
            op(*pointers, *shape)

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                cpu_moe.CPUUnquantizedExperts,
                "process_weights_after_loading",
                prepare,
            )
        )
        stack.enter_context(patch.object(cpu_moe, "_python_unquantized_moe", dispatch))
        yield (
            fused_prefill if fused_op is not None else None,
            retained_routed if retained_op is not None else None,
            partial(retained_routed, device_experts=None)
            if retained_bounds_op is not None else None,
        )


@contextmanager
def moe_decode_dispatch(
    library: ctypes.CDLL,
    calls: dict[str, int],
    *,
    router_path: Path | None = None,
    codec=None,
    fused_prefill=None,
    retained_routed=None,
    retained_bounds=None,
    pacc: "PACCLinearBackend | None" = None,
):
    """Specialize TP1 MoE using the existing CPU router and shared expert."""
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import cpu_moe
    from vllm.model_executor.layers.fused_moe.router.cpu_router import CPURouter
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
    from vllm.model_executor.layers.linear import (
        RowParallelLinear,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.models.qwen3_next import (
        Qwen3NextMLP,
        Qwen3NextSparseMoeBlock,
    )

    baseline = Qwen3NextSparseMoeBlock.forward
    baseline_shared = Qwen3NextMLP.forward
    max_batch = small_batch_limit(library)
    shared_op = getattr(library, "rvv_shared_expert_bf16", None)
    shared_swiglu = pacc is not None and pacc.gemm_shared_swiglu is not None
    layer_op = None
    batch_layer_op = None
    tile = None
    route_pointer = None
    parallel_route = None
    silu = sigmoid = None
    if router_path is not None:
        router_library = ctypes.CDLL(str(router_path.resolve()))
        route = router_library.rvv_torch_topk_softmax
        route_pointer = ctypes.cast(route, ctypes.c_void_p)
        parallel_route = getattr(router_library, "rvv_moe_get_parallel_router", None)
        layer_op = library.rvv_moe_layer_bf16
        layer_op.restype = ctypes.c_int
        layer_op.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_long] * 5
        batch_layer_op = getattr(library, "rvv_moe_batch_layer_bf16", None)
        if batch_layer_op is not None:
            batch_layer_op.restype = ctypes.c_int
            batch_layer_op.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_long] * 2
            tile = library.rvv_bf16_tile()
    if shared_op is not None:
        shared_op.restype = None
        shared_op.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_long] * 2
    if shared_op is not None or shared_swiglu:
        values = torch.arange(65536, dtype=torch.int32).to(torch.int16)
        values = values.view(torch.bfloat16)
        silu = torch.nn.functional.silu(values)
    if shared_op is not None:
        sigmoid = torch.sigmoid(values)

    def shared_forward(layer, x):
        if (
            pacc is None
            or pacc.gemm_shared_swiglu is None
            or pacc.shared_input_token(x) is None
            or type(layer) is not Qwen3NextMLP
            or layer.expert_gate is None
            or type(layer.act_fn) is not SiluAndMul
        ):
            return baseline_shared(layer, x)
        projection = layer.down_proj
        if (
            type(projection) is not RowParallelLinear
            or type(projection.quant_method) is not UnquantizedLinearMethod
            or projection.tp_size != 1
            or projection.bias is not None
            or not projection.return_bias
        ):
            return baseline_shared(layer, x)
        down = getattr(getattr(projection, "cpu_linear", None), "rvv_packed", None)
        if (
            down is None
            or down.pacc is not pacc
            or (down.n, down.k) != (2048, 512)
            or down.pacc_weight is None
            or down.pacc_weight.shared_paired is None
        ):
            return baseline_shared(layer, x)
        gate_up, _ = layer.gate_up_proj(x)
        out = pacc.run_shared_swiglu(gate_up, down.pacc_weight.shared_paired, silu)
        if out is None:
            activation = maybe_fused_act_quant(layer.act_fn, gate_up, projection)
            out, _ = projection(activation)
        return torch.sigmoid(layer.expert_gate(x)[0]) * out

    @cache
    def plan(layer):
        runner = layer.experts
        if not isinstance(runner, MoERunner):
            return None
        routed = runner.routed_experts
        config = runner.moe_config
        kernel = getattr(routed.quant_method, "moe_kernel", None)
        experts = getattr(kernel, "fused_experts", None)
        shared = layer.shared_expert
        parallel_sizes = (
            config.tp_size,
            config.dp_size,
            config.ep_size,
            config.pcp_size,
        )
        if (
            parallel_sizes != (1, 1, 1, 1)
            or not config.hidden_dim == config.hidden_dim_unpadded == 2048
            or type(runner.router) is not CPURouter
            or not isinstance(experts, cpu_moe.CPUUnquantizedExperts)
            or not experts._cpu_reference
            or layer.enable_eplb
            or layer.is_sequence_parallel
            or layer.replicate_shared_expert
            or layer.is_fused_shared_expert_enabled
            or shared is None
            or runner.shared_experts is None
            or runner.shared_experts._layer is not shared
            or runner.gate is not layer.gate
            or runner._fse_fuse_gate
            or runner.routed_input_transform is not None
            or runner.routed_output_transform is not None
            or runner.routed_scaling_factor != 1.0
            or routed.apply_router_weight_on_input
            or routed.expert_map is not None
            or routed.activation is not MoEActivation.SILU
            or routed.w13_weight.shape != (256, 1024, 2048)
            or routed.w2_weight.shape != (256, 2048, 512)
            or routed.w13_weight.dtype != torch.bfloat16
            or routed.w2_weight.dtype != torch.bfloat16
        ):
            return None

        weights = None
        projections = ()
        if shared_op is not None and shared.expert_gate is not None:
            projections = (shared.gate_up_proj, shared.down_proj, shared.expert_gate)
            decode = tuple(
                getattr(getattr(layer, "cpu_linear", None), "rvv_decode", None)
                for layer in projections
            )
            if all(op is not None for op in decode) and tuple(
                op.weight.shape for op in decode
            ) == ((1024, 2048), (2048, 512), (1, 2048)):
                weights = tuple(op.weight for op in decode)
        router_weight = None
        batch_weights = None
        router = runner.router
        if (
            layer_op is not None
            and projections
            and runner.gate.out_dtype in (None, torch.bfloat16, torch.float32)
            and router.top_k == 8
            and router.global_num_experts == 256
            and router.renormalize
            and router.scoring_func == "softmax"
            and not router.use_grouped_topk
            and router.routed_scaling_factor == 1.0
            and router.e_score_correction_bias is None
            and router.custom_routing_function is None
            and router.eplb_state is None
            and all(
                tensor.device.type == "cpu" and tensor.is_contiguous()
                for tensor in (routed.w13_weight, routed.w2_weight)
            )
        ):
            gate = getattr(getattr(runner.gate, "cpu_linear", None), "rvv_decode", None)
            if (
                weights is not None
                and gate is not None
                and (
                    gate.weight.shape == (256, 2048)
                    and gate.weight.device.type == "cpu"
                    and gate.weight.dtype == torch.bfloat16
                    and gate.weight.is_contiguous()
                )
            ):
                router_weight = gate.weight
            if batch_layer_op is not None and getattr(
                shared.expert_gate, "out_dtype", None
            ) in (None, torch.bfloat16):
                packed = tuple(
                    getattr(getattr(proj, "cpu_linear", None), "rvv_packed", None)
                    for proj in (runner.gate, *projections)
                )
                shapes = ((256, 2048), (1024, 2048), (2048, 512), (1, 2048))
                if all(
                    op is not None
                    and op.weight.shape == ((n + tile - 1) // tile, k, tile)
                    and op.weight.device.type == "cpu"
                    and op.weight.dtype == torch.bfloat16
                    and op.weight.is_contiguous()
                    for op, (n, k) in zip(packed, shapes, strict=True)
                ):
                    batch_weights = tuple(op.weight for op in packed)
        return runner, routed, shared, weights, router_weight, batch_weights

    def retained_prefill(layer, hidden_states, rows):
        if (
            not hidden_states.is_contiguous()
            or hidden_states.device.type != "cpu"
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.ndim != 2
            or hidden_states.size(1) != 2048
        ):
            return None
        selected = plan(layer)
        if selected is None:
            return None
        runner, routed, shared, _, _, _ = selected
        router = runner.router
        if (
            router.top_k != 8
            or router.global_num_experts != 256
            or router.capture_fn is not None
            or getattr(router, "_routing_replay_out", None) is not None
            or type(shared) is not Qwen3NextMLP
            or type(shared.act_fn) is not SiluAndMul
            or shared.expert_gate is None
            or shared.expert_gate.bias is not None
            or shared.gate_up_proj.bias is not None
            or shared.down_proj.bias is not None
            or type(shared.down_proj) is not RowParallelLinear
            or type(shared.down_proj.quant_method) is not UnquantizedLinearMethod
            or not shared.down_proj.return_bias
        ):
            return None
        up, down, gate = (
            getattr(getattr(proj, "cpu_linear", None), "rvv_packed", None)
            for proj in (shared.gate_up_proj, shared.down_proj, shared.expert_gate)
        )
        if gate is None or (gate.n, gate.k) != (1, 2048) or any(
            op is None
            or op.pacc is not pacc
            or (op.n, op.k) != shape
            or op.pacc_weight is None
            or op.pacc_weight.shared_paired is None
            for op, shape in ((up, (1024, 2048)), (down, (2048, 512)))
        ):
            return None

        if rows is None:
            # The guarded device router preserves the packed CPU reduction.
            # Use that same CPU projection for the compact set of rows.
            router_projection = getattr(
                getattr(runner.gate, "cpu_linear", None), "rvv_packed", None
            )
            if (
                router_projection is None
                or router_projection.pacc is not pacc
                or router_projection.pacc_weight is None
                or router_projection.pacc_weight.router_bounds is None
                or (router_projection.n, router_projection.k) != (256, 2048)
                or runner.gate.out_dtype not in (None, torch.bfloat16)
            ):
                return None
            logits = router_projection(hidden_states)
        else:
            with pacc.reuse_shared_input(hidden_states):
                logits, _ = runner.gate(hidden_states)
                if pacc._packed_shared_input is not pacc.shared_input_token(hidden_states):
                    return None
        weights, ids = router.select_experts(
            hidden_states=hidden_states, router_logits=logits,
            topk_indices_dtype=runner._quant_method.topk_indices_dtype,
        )
        if rows is None:
            inputs = hidden_states
            routed_out = retained_bounds(
                routed, inputs, ids.int().contiguous(), weights.float().contiguous()
            )
        else:
            # Use the full group sizes to preserve CPU and X390 reduction order.
            counts = torch.bincount(ids.flatten().long(), minlength=256)
            device_experts = (counts >= pacc.min_w2_rows).to(torch.uint8)
            inputs = hidden_states.index_select(0, rows)
            routed_out = retained_routed(
                routed, inputs, ids.index_select(0, rows).int().contiguous(),
                weights.index_select(0, rows).float().contiguous(), device_experts,
            )
        if routed_out is None:
            return None
        gate_up = pacc.run_shared_gate_up(inputs, up.pacc_weight.shared_paired)
        if gate_up is None:
            return None
        shared_out = pacc.run_shared_swiglu(gate_up, down.pacc_weight.shared_paired, silu)
        if shared_out is None:
            return None
        shared_out = torch.sigmoid(gate(inputs)) * shared_out
        if rows is None:
            lower, upper = routed_out
            return shared_out + lower, shared_out + upper
        return hidden_states.index_copy_(0, rows, shared_out + routed_out)

    def forward(layer, hidden_states, already_sequence_parallel=False):
        if (
            already_sequence_parallel
            or hidden_states.ndim != 2
            or hidden_states.size(0) < 1
            or hidden_states.size(1) != 2048
            or hidden_states.device.type != "cpu"
            or hidden_states.dtype != torch.bfloat16
        ):
            return baseline(layer, hidden_states, already_sequence_parallel)
        if hidden_states.size(0) > max_batch:
            if (
                pacc is not None
                and pacc.gemm_shared_paired is not None
                and hidden_states.size(0) >= 512
                and hidden_states.is_contiguous()
            ):
                with pacc.reuse_shared_input(hidden_states):
                    return baseline(layer, hidden_states, already_sequence_parallel)
            return baseline(layer, hidden_states, already_sequence_parallel)
        selected = plan(layer)
        if selected is None:
            return baseline(layer, hidden_states, already_sequence_parallel)
        runner, routed, shared, shared_weights, router_weight, batch_weights = selected
        batch = hidden_states.size(0)
        native_routing = (
            hidden_states.is_contiguous()
            and runner.router.capture_fn is None
            and getattr(runner.router, "_routing_replay_out", None) is None
        )
        encoded = None
        if codec is not None and native_routing:
            weight_key = routed.w13_weight.data_ptr(), routed.w2_weight.data_ptr()
            encoded = codec.weights(*weight_key)
        codec_arg = (encoded,) if encoded is not None else ()

        if native_routing and batch > 1 and batch_weights is not None:
            output = torch.empty_like(hidden_states)
            gate, *shared_packed = batch_weights
            buffers = (
                hidden_states,
                gate,
                routed.w13_weight,
                routed.w2_weight,
                *shared_packed,
                silu,
                sigmoid,
                output,
            )
            batch_op = codec.batch if encoded is not None else batch_layer_op
            arguments = (
                *(tensor.data_ptr() for tensor in buffers),
                route_pointer,
                batch,
                runner.gate.out_dtype == torch.float32,
                *codec_arg,
            )
            routed_batch = (
                fused_prefill is not None
                and encoded is not None
                and 192 <= batch <= 384
                and fused_prefill(arguments, weight_key, batch)
            )
            if routed_batch or batch_op(*arguments):
                key = "rvv_moe_batch_layer"
                calls[key] = calls.get(key, 0) + 1
                if encoded is not None:
                    calls["rvv_moe_codec"] = calls.get("rvv_moe_codec", 0) + 1
                return output

        if native_routing and batch == 1 and router_weight is not None:
            output = torch.empty_like(hidden_states)
            buffers = (
                hidden_states,
                router_weight,
                routed.w13_weight,
                routed.w2_weight,
                *shared_weights,
                silu,
                sigmoid,
                output,
            )
            single_op = codec.single if encoded is not None else layer_op
            if single_op(
                *(tensor.data_ptr() for tensor in buffers),
                route_pointer,
                2048,
                512,
                256,
                8,
                runner.gate.out_dtype == torch.float32,
                *codec_arg,
            ):
                calls["rvv_moe_layer"] = calls.get("rvv_moe_layer", 0) + 1
                if encoded is not None:
                    calls["rvv_moe_codec"] = calls.get("rvv_moe_codec", 0) + 1
                return output

        logits, _ = runner.gate(hidden_states)
        if shared_weights is not None and batch == 1:
            x = hidden_states.contiguous()
            shared_output = torch.empty_like(x)
            buffers = (x, *shared_weights, silu, sigmoid, shared_output)
            shared_op(*(buf.data_ptr() for buf in buffers), 2048, 512)
            calls["rvv_moe_shared"] = calls.get("rvv_moe_shared", 0) + 1
        else:
            shared_output = shared(hidden_states)
        weights, ids = runner.router.select_experts(
            hidden_states=hidden_states,
            router_logits=logits,
            topk_indices_dtype=routed.quant_method.topk_indices_dtype,
        )
        output = torch.empty_like(hidden_states)
        cpu_moe._python_unquantized_moe(
            output,
            hidden_states,
            routed.w13_weight,
            routed.w2_weight,
            weights,
            ids,
            routed.activation,
            False,
        )
        calls["rvv_moe_direct"] = calls.get("rvv_moe_direct", 0) + 1
        return shared_output + output

    with ExitStack() as stack:
        if parallel_route is not None:
            register = getattr(library, "rvv_moe_set_parallel_router", None)
            if register is not None:
                parallel_route.argtypes = []
                parallel_route.restype = ctypes.c_void_p
                register.argtypes = [ctypes.c_void_p]
                register.restype = ctypes.c_void_p
                if parallel_route() == route_pointer.value:
                    previous = register(route_pointer)
                    stack.callback(register, previous)
        stack.enter_context(patch.object(Qwen3NextSparseMoeBlock, "forward", forward))
        if shared_swiglu:
            stack.enter_context(patch.object(Qwen3NextMLP, "forward", shared_forward))
        yield (
            (plan, silu, sigmoid, route_pointer),
            retained_prefill if retained_routed is not None and shared_swiglu else None,
            partial(retained_prefill, rows=None)
            if retained_bounds is not None and shared_swiglu else None,
        )
