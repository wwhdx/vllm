# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Retain the original safetensors mappings for fused CPU expert weights."""

import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import regex as re
import torch

_EXPERT_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts$")
_DRAFT_SEGMENTS = frozenset({"mtp", "draft", "draft_model", "eagle", "eagle_head"})


def _expert_layer_index(layer_name: str) -> int | None:
    """Return the target decoder layer index for an expert module name.

    MTP draft models reuse ``layers.0`` under ``mtp.layers.0`` (or a draft
    model prefix).  Those weights belong to a different checkpoint namespace
    and must never be mapped onto the target's layer 0.
    """
    segments = layer_name.split(".")
    if _DRAFT_SEGMENTS.intersection(segments):
        return None
    match = _EXPERT_LAYER.search(layer_name)
    return int(match[1]) if match is not None else None


_PARAMETERS = {
    "gate_up_proj": ("w13_weight", (256, 1024, 2048)),
    "down_proj": ("w2_weight", (256, 2048, 512)),
}


def _checkpoint_ranges(directory: Path, num_layers: int):
    index = directory / "model.safetensors.index.json"
    if not index.is_file():
        return {}
    weights = json.loads(index.read_text())["weight_map"]
    ranges, headers = {}, {}
    for layer in range(num_layers):
        for suffix, (_, shape) in _PARAMETERS.items():
            key = f"model.language_model.layers.{layer}.mlp.experts.{suffix}"
            file = weights.get(key)
            if file is None:
                continue
            path = (directory / file).resolve()
            if path not in headers:
                with path.open("rb") as shard:
                    size = int.from_bytes(shard.read(8), "little")
                    headers[path] = (8 + size, json.loads(shard.read(size)))
            base, header = headers[path]
            spec = header[key]
            if spec["dtype"] == "BF16" and tuple(spec["shape"]) == shape:
                start, end = spec["data_offsets"]
                ranges[layer, suffix] = (str(path), base + start, end - start)
    return ranges


def _is_mapped_weight(tensor: torch.Tensor, path: str, offset: int, size: int) -> bool:
    if tensor.nbytes != size:
        return False
    pointer = tensor.data_ptr()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or fields[5] != path or not fields[1].endswith("p"):
            continue
        begin, end = (int(value, 16) for value in fields[0].split("-"))
        if begin <= pointer and pointer + size <= end:
            return int(fields[2], 16) + pointer - begin == offset
    return False


@contextmanager
def mmap_expert_weights(config, calls: dict[str, int]):
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    model = config.model_config
    text = model.hf_text_config
    if (
        text.model_type != "qwen3_5_moe_text"
        or model.dtype != torch.bfloat16
        or model.quantization is not None
        or config.parallel_config.world_size != 1
        or config.lora_config is not None
    ):
        yield
        return
    ranges = _checkpoint_ranges(Path(model.model), text.num_hidden_layers)
    regular_load = RoutedExperts.load_weights
    retained = {}

    def load(layer, weights):
        index = _expert_layer_index(getattr(layer, "layer_name", ""))
        if (
            index is None
            or layer.is_fused_checkpoint_transposed
            or layer.shared_expert_online_loader is not None
            or layer.moe_config.num_logical_experts != 256
            or layer.moe_config.num_experts != 256
        ):
            yield from regular_load(layer, weights)
            return
        for name, tensor in weights:
            checkpoint = name.removesuffix(".weight")
            region = ranges.get((index, checkpoint))
            if region is not None:
                param_name, shape = _PARAMETERS[checkpoint]
                param = getattr(layer, param_name)
                if (
                    tensor.device.type == param.device.type == "cpu"
                    and tensor.dtype == param.dtype == torch.bfloat16
                    and tensor.shape == param.shape == shape
                    and tensor.is_contiguous()
                    and param.is_contiguous()
                    and _is_mapped_weight(tensor, *region)
                ):
                    param.data = tensor
                    retained[layer, param_name] = (tensor.data_ptr(), tensor.nbytes)
                    yield param_name
                    continue
            yield from regular_load(layer, ((name, tensor),))

    if ranges:
        with patch.object(RoutedExperts, "load_weights", load):
            yield
    else:
        yield
    mapped_bytes = [
        size
        for (layer, name), (pointer, size) in retained.items()
        if getattr(layer, name).data_ptr() == pointer
    ]
    calls["rvv_mmap_expert_tensors"] = len(mapped_bytes)
    calls["rvv_mmap_expert_bytes"] = sum(mapped_bytes)
