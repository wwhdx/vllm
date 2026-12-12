# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Optional lossless weights for the RVV benchmark paths."""

import ctypes
import mmap
import os
from pathlib import Path
from unittest.mock import patch

import torch

from .rvv_linear_backend import small_batch_limit


class _CodecMatrix(ctypes.Structure):
    _fields_ = [
        ("headers", ctypes.c_void_p),
        ("payload", ctypes.c_void_p),
        ("offsets", ctypes.c_void_p),
    ]


class _ExpertWeights(ctypes.Structure):
    _fields_ = [("gate_up", _CodecMatrix), ("down", _CodecMatrix)]


class _PackedExpertWeights(_ExpertWeights):
    _fields_ = [
        ("packed_gate_up", ctypes.c_void_p),
        ("packed_down", ctypes.c_void_p),
    ]


class _CompactExpertWeights(_PackedExpertWeights):
    _fields_ = [("packed_gate", _CodecMatrix)]


class _TileExpertWeights(_CompactExpertWeights):
    _fields_ = [("packed_down_codec", _CodecMatrix)]


def _require_codec_support(library):
    isas = [
        line.split(":", 1)[1].strip().split("_")
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("isa") and ":" in line
    ]
    if not isas or not all("zvbb" in isa for isa in isas):
        raise ValueError("The RVV weight codec requires Zvbb on all cores")
    if library.rvv_bf16_tile() != 16:
        raise ValueError("The RVV weight codec requires a 128-bit vector length")
    if not hasattr(library, "rvv_encode_12bit_weights"):
        raise ValueError("Build the RVV weight codec with Zvbb enabled")


def _codec_huge_page_size() -> int:
    if not hasattr(mmap, "MADV_HUGEPAGE"):
        return 0
    try:
        return int(
            Path("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size").read_text()
        )
    except (OSError, ValueError):
        return 0


def _expert_codec_page_size() -> int:
    if os.environ.get("RVV_MOE_CODEC_THP") != "1":
        return 0
    return _codec_huge_page_size()


def _codec_payload(size: int, page_size: int) -> torch.Tensor:
    if page_size > mmap.PAGESIZE and size >= page_size:
        try:
            buf = mmap.mmap(
                -1, size + page_size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
            )
            base = ctypes.addressof(ctypes.c_ubyte.from_buffer(buf))
            buf.madvise(mmap.MADV_HUGEPAGE)
            # frombuffer owns a reference to the mapping for the tensor lifetime.
            return torch.frombuffer(
                buf, dtype=torch.uint8, count=size, offset=-base % page_size
            )
        except OSError:
            pass
    return torch.empty(size, dtype=torch.uint8)


def _encode_matrix(weight, plan, encode, limit, *, page_size: int = 0):
    cols = weight.size(-1)
    rows = weight.numel() // cols
    headers = torch.empty((rows, cols // 64), dtype=torch.uint8)
    offsets = torch.empty(rows + 1, dtype=torch.int64)
    size = plan(weight.data_ptr(), headers.data_ptr(), offsets.data_ptr(), rows, cols)
    if not size or size + headers.nbytes + offsets.nbytes >= limit:
        return ()
    payload = _codec_payload(size, page_size)
    encode(
        weight.data_ptr(),
        headers.data_ptr(),
        payload.data_ptr(),
        offsets.data_ptr(),
        rows,
        cols,
    )
    return headers, payload, offsets


def _bind_weight_codec(plan, encode):
    plan.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_long] * 2
    plan.restype = ctypes.c_uint64
    encode.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_long] * 2
    encode.restype = None

    def prepare(weight):
        buffers = _encode_matrix(weight, plan, encode, weight.nbytes * 9 // 10)
        if not buffers:
            return None
        return _CodecMatrix(*(tensor.data_ptr() for tensor in buffers)), buffers

    return prepare


def bind_packed_weight_codec(library):
    _require_codec_support(library)
    return _bind_weight_codec(
        library.rvv_plan_12bit_weights, library.rvv_encode_packed_gate_32
    )


def bind_lm_head_codec(library, calls):
    encode = bind_packed_weight_codec(library)
    plan_tiles = getattr(library, "rvv_plan_lm_head_tiles", None)
    encode_tiles = getattr(library, "rvv_encode_lm_head_tiles", None)
    if plan_tiles is not None and encode_tiles is not None:
        encode_direct = _bind_weight_codec(plan_tiles, encode_tiles)
    else:
        encode_direct = None
    gemv = library.rvv_lm_head_gemv_codec
    gemm = library.rvv_lm_head_gemm_codec
    gemv.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_long] * 2
    gemm.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_long] * 3
    gemv.restype = gemm.restype = None

    def prepare(raw, make_packed, *, direct):
        if raw.k != 2048 or not raw.n or raw.n % 16:
            return None, make_packed()
        tile_elements = raw.k * 16
        if direct and encode_direct is not None:
            # The view supplies the codec dimensions. The native encoder
            # transposes each block as it reads the row-major weights.
            batch_matrix = encode_direct(raw.weight.view(-1, tile_elements))
            packed = None if batch_matrix is not None else make_packed()
            if packed is None:
                key = "rvv_lm_head_saved_packed_bytes"
                calls[key] = calls.get(key, 0) + raw.weight.nbytes
        else:
            packed = make_packed()
            batch_matrix = encode(packed.weight.view(-1, tile_elements))

        single_matrix = encode(raw.weight)
        for matrix in (single_matrix, batch_matrix):
            if matrix is not None:
                key = "rvv_lm_head_codec_bytes"
                calls[key] = calls.get(key, 0) + sum(t.nbytes for t in matrix[1])
        if single_matrix is None and batch_matrix is None:
            return None, packed

        def project(x):
            if (
                not x.ndim
                or x.device.type != "cpu"
                or x.dtype != torch.bfloat16
                or x.size(-1) != raw.k
            ):
                return None
            rows = x.numel() // raw.k
            shape = (*x.shape[:-1], raw.n)
            if rows == 0:
                return x.new_empty(shape)
            if rows == 1:
                matrix = single_matrix
            else:
                matrix = batch_matrix if packed is None or rows <= 8 else None
            if matrix is None:
                return None
            x = x.contiguous()
            out = x.new_empty(shape)
            descriptor, _ = matrix
            args = (x.data_ptr(), ctypes.byref(descriptor), out.data_ptr())
            if rows == 1:
                gemv(*args, raw.k, raw.n)
            else:
                gemm(*args, rows, raw.k, raw.n)
            key = f"rvv_lm_head_codec_batch_{rows}"
            calls[key] = calls.get(key, 0) + 1
            return out

        return project, packed

    return prepare


class ExpertCodec:
    def __init__(
        self,
        library: ctypes.CDLL,
        calls: dict[str, int],
        *,
        compact_gate: bool = False,
        compact_down: bool = False,
    ):
        _require_codec_support(library)
        self.calls = calls
        self.max_batch = small_batch_limit(library)
        self.compact_gate = compact_gate
        self.compact_down = compact_down
        self.payload_page_size = _expert_codec_page_size()
        self.storage = {}
        self._packed_weights = {}
        self.plan = library.rvv_plan_12bit_weights
        self.plan.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_long] * 2
        self.plan.restype = ctypes.c_uint64
        self.encode = library.rvv_encode_12bit_weights
        self.encode.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_long] * 2
        self.encode.restype = None
        self.paired = library.rvv_moe_paired_codec_bf16
        self.paired.argtypes = (
            [ctypes.c_void_p] * 10 + [ctypes.c_long] * 4 + [ctypes.c_void_p]
        )
        self.paired.restype = ctypes.c_int
        self.single = library.rvv_moe_layer_codec_bf16
        self.single.argtypes = (
            [ctypes.c_void_p] * 11 + [ctypes.c_long] * 5 + [ctypes.c_void_p]
        )
        self.single.restype = ctypes.c_int
        if compact_gate or compact_down:
            self.encode_tiles = getattr(library, "rvv_encode_packed_gate_32", None)
            if self.encode_tiles is None:
                raise ValueError(
                    "Rebuild the RVV library with packed tile codec support"
                )
            self.encode_tiles.argtypes = self.encode.argtypes
            self.encode_tiles.restype = None
        if compact_down:
            self.batch = getattr(library, "rvv_moe_batch_layer_tile_codec_bf16", None)
            self.prefill = getattr(library, "rvv_moe_packed_down_codec_bf16", None)
            if self.batch is None or self.prefill is None:
                raise ValueError(
                    "Rebuild the RVV library with packed down codec support"
                )
            self.prefill.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_long] * 4
            self.prefill.restype = None
        elif compact_gate:
            self.batch = getattr(
                library, "rvv_moe_batch_layer_compact_codec_bf16", None
            )
            if self.batch is None:
                raise ValueError(
                    "Rebuild the RVV library with packed gate codec support"
                )
        else:
            self.batch = (
                getattr(library, "rvv_moe_batch_layer_packed_codec_bf16", None)
                or library.rvv_moe_batch_layer_codec_bf16
            )
        self.batch.argtypes = (
            [ctypes.c_void_p] * 11 + [ctypes.c_long] * 2 + [ctypes.c_void_p]
        )
        self.batch.restype = ctypes.c_int

    def _encode(self, weight, *, tile_kind=None):
        limit = weight.nbytes * 9 // 10 if tile_kind else weight.nbytes
        encode = self.encode_tiles if tile_kind else self.encode
        buffers = _encode_matrix(
            weight,
            self.plan,
            encode,
            limit,
            page_size=self.payload_page_size if tile_kind is None else 0,
        )
        if not buffers:
            return buffers
        key = (
            f"rvv_compact_packed_{tile_kind}_bytes"
            if tile_kind
            else "rvv_moe_codec_bytes"
        )
        self.calls[key] = self.calls.get(key, 0) + sum(t.nbytes for t in buffers)
        return buffers

    def weights(self, gate_up: int, down: int) -> int | None:
        encoded = self.storage.get((gate_up, down))
        return ctypes.addressof(encoded[0]) if encoded is not None else None

    def down_tiles(self, gate_up: int, down: int) -> int:
        return ctypes.addressof(self.storage[gate_up, down][0].packed_down_codec)

    def attach_packed(
        self, gate_up: int, down: int, packed: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        key = gate_up, down
        encoded = self.storage.get(key)
        gate, down_weight = packed
        if encoded is not None:
            descriptor = encoded[0]
            descriptor.packed_gate_up = gate.data_ptr()
            descriptor.packed_down = down_weight.data_ptr()
            compact_gate = ()
            if self.compact_gate:
                tile_elements = gate.size(-2) * gate.size(-1)
                compact_gate = self._encode(
                    gate.view(-1, tile_elements), tile_kind="gate"
                )
                descriptor.packed_gate = _CodecMatrix(
                    *(t.data_ptr() for t in compact_gate)
                )
                if compact_gate:
                    count = "rvv_compact_packed_gate_layers"
                    self.calls[count] = self.calls.get(count, 0) + 1
            compact_down = ()
            if self.compact_down:
                tile_elements = down_weight.size(-2) * down_weight.size(-1)
                compact_down = self._encode(
                    down_weight.view(-1, tile_elements), tile_kind="down"
                )
                descriptor.packed_down_codec = _CodecMatrix(
                    *(t.data_ptr() for t in compact_down)
                )
                if compact_down:
                    count = "rvv_compact_packed_down_layers"
                    self.calls[count] = self.calls.get(count, 0) + 1
                    saved = "rvv_compact_packed_down_saved_bytes"
                    self.calls[saved] = (
                        self.calls.get(saved, 0)
                        + down_weight.nbytes
                        - sum(t.nbytes for t in compact_down)
                    )
                    descriptor.packed_down = None
                    down_weight = None
            self._packed_weights[key] = gate, down_weight, compact_gate, compact_down
            self.calls["rvv_moe_packed_codec_layers"] = len(self._packed_weights)
        return gate, down_weight

    def prepare_weights(self):
        from vllm.model_executor.layers.fused_moe.experts.cpu_moe import (
            CPUUnquantizedExperts,
        )

        prepare = CPUUnquantizedExperts.process_weights_after_loading

        def load(experts, layer):
            prepare(experts, layer)
            w1, w2 = layer.w13_weight, layer.w2_weight
            if (
                not experts._cpu_reference
                or (w1.shape, w2.shape) != ((256, 1024, 2048), (256, 2048, 512))
                or any(
                    t.device.type != "cpu"
                    or t.dtype != torch.bfloat16
                    or not t.is_contiguous()
                    for t in (w1, w2)
                )
            ):
                return
            key = w1.data_ptr(), w2.data_ptr()
            if key in self.storage:
                return
            gate_up = self._encode(w1)
            if not gate_up:
                return
            down = self._encode(w2)
            if self.compact_down:
                descriptor = _TileExpertWeights
            elif self.compact_gate:
                descriptor = _CompactExpertWeights
            else:
                descriptor = _PackedExpertWeights
            weights = descriptor(
                _CodecMatrix(*(t.data_ptr() for t in gate_up)),
                _CodecMatrix(*(t.data_ptr() for t in down)),
            )
            # Keep the original tensors and the backing buffers alive with
            # the descriptor used by the native decoder plans.
            self.storage[key] = (weights, w1, w2, gate_up, down)
            self.calls["rvv_moe_codec_layers"] = len(self.storage)

        return patch.object(
            CPUUnquantizedExperts, "process_weights_after_loading", load
        )
