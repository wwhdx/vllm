# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Use the RVV MoE prototype in the offline CPU inference benchmark."""

import ctypes
from contextlib import ExitStack, contextmanager, nullcontext
from functools import cache
from pathlib import Path
from threading import local
from unittest.mock import patch

import torch

from benchmarks.kernels.cpu.rvv_linear_backend import small_batch_limit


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
    packed_workspace = local()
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
        packed = []
        for weight in (w1, w2):
            num_experts, n, k = weight.shape
            dst = torch.empty(
                (num_experts, (n + tile - 1) // tile, k, tile),
                dtype=weight.dtype,
                device=weight.device,
            )
            pack(weight.data_ptr(), dst.data_ptr(), num_experts, k, n)
            packed.append(dst)
        key = w1.data_ptr(), w2.data_ptr()
        layout = packed[0], packed[1]
        packed_weights[key] = (
            codec.attach_packed(*key, layout) if codec is not None else layout
        )
        calls["rvv_moe_packed_layers"] = len(packed_weights)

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
                if down_weight is None:
                    prefill_op = codec.prefill
                    down_pointer = codec.down_tiles(*weight_key)
                else:
                    prefill_op = packed_activation_op or packed_op
                    down_pointer = down_weight.data_ptr()
                prefill_op(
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
        yield


@contextmanager
def moe_decode_dispatch(
    library: ctypes.CDLL,
    calls: dict[str, int],
    *,
    router_path: Path | None = None,
    codec=None,
):
    """Specialize small TP1 batches using the existing CPU router."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import cpu_moe
    from vllm.model_executor.layers.fused_moe.router.cpu_router import CPURouter
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.model_executor.models.qwen3_next import Qwen3NextSparseMoeBlock

    baseline = Qwen3NextSparseMoeBlock.forward
    max_batch = small_batch_limit(library)
    shared_op = getattr(library, "rvv_shared_expert_bf16", None)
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
        values = torch.arange(65536, dtype=torch.int32).to(torch.int16)
        values = values.view(torch.bfloat16)
        silu = torch.nn.functional.silu(values)
        sigmoid = torch.sigmoid(values)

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

    def forward(layer, hidden_states, already_sequence_parallel=False):
        if (
            already_sequence_parallel
            or hidden_states.ndim != 2
            or not 1 <= hidden_states.size(0) <= max_batch
            or hidden_states.size(1) != 2048
            or hidden_states.device.type != "cpu"
            or hidden_states.dtype != torch.bfloat16
        ):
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
        encoded = (
            codec.weights(routed.w13_weight.data_ptr(), routed.w2_weight.data_ptr())
            if codec is not None and native_routing
            else None
        )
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
            if batch_op(
                *(tensor.data_ptr() for tensor in buffers),
                route_pointer,
                batch,
                runner.gate.out_dtype == torch.float32,
                *codec_arg,
            ):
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
        yield plan, silu, sigmoid, route_pointer
