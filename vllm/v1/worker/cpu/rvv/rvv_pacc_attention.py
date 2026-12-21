# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import pairwise
from math import isqrt
from typing import TYPE_CHECKING

import torch

from vllm import _cpu_ops as ops
from vllm import envs
from vllm.config import get_layers_from_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.cpu_attn import (
    CPUAttentionBackendImpl,
    CPUAttentionMetadata,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from .rvv_pacc_backend import PACCLinearBackend

logger = init_logger(__name__)

_QUERY_SCALE = 1.0 / 16.0
_KV_ALIGNMENT = 32
_WORK_SHARE_SCALE = 1000


class _AttentionRequest(ctypes.Structure):
    # Keep in sync with PaccAttentionRequest in rvv_pacc_attention.h.
    _fields_ = [
        ("query", ctypes.c_void_p),
        ("key", ctypes.c_void_p),
        ("value", ctypes.c_void_p),
        ("output", ctypes.c_void_p),
        ("pages", ctypes.c_void_p),
        ("query_stride", ctypes.c_int64),
        ("query_head_stride", ctypes.c_int64),
        ("cache_stride", ctypes.c_int64),
        ("cache_head_stride", ctypes.c_int64),
        ("query_tokens", ctypes.c_int32),
        ("kv_tokens", ctypes.c_int32),
        ("page_size", ctypes.c_int32),
    ]


@dataclass(frozen=True)
class _CPUAttentionSpan:
    queries: slice
    pages: torch.Tensor
    offsets: torch.Tensor
    seq_lens: torch.Tensor
    scheduler: torch.Tensor


@dataclass(frozen=True)
class PACCPrefillPlan:
    request: int
    queries: slice
    kv_tokens: int
    cpu_spans: tuple[_CPUAttentionSpan, ...]


PACCPrefillSchedule = PACCPrefillPlan | tuple[PACCPrefillPlan, ...]


class PACCAttentionBackend:
    def __init__(
        self,
        pacc: "PACCLinearBackend",
        submit,
        wait,
        supports_prefill,
        tiled_kv: bool = False,
    ):
        self.pacc = pacc
        self.submit = submit
        self.wait = wait
        self.supports_prefill = supports_prefill
        self.tiled_kv = tiled_kv
        cpu_share = getattr(pacc.library, "rvv_pacc_attention_cpu_share", None)
        self.cpu_share: int | None = None
        if cpu_share is not None:
            cpu_share.argtypes = []
            cpu_share.restype = ctypes.c_int
            self.cpu_share = cpu_share()
        self.cpu_share_for_kv = (
            getattr(pacc.library, "rvv_pacc_attention_cpu_share_for_kv", None)
            if tiled_kv
            else None
        )
        if self.cpu_share_for_kv is not None:
            self.cpu_share_for_kv.argtypes = [ctypes.c_int]
            self.cpu_share_for_kv.restype = ctypes.c_int
        # A nonnegative result from this ABI includes a full-device
        # launch. The old ABI used zero to indicate no recommendation.
        self.plan_prefix = (
            getattr(pacc.library, "rvv_pacc_attention_plan_prefix", None)
            if tiled_kv
            else None
        )
        if self.plan_prefix is not None:
            self.plan_prefix.argtypes = [ctypes.c_int, ctypes.c_int]
            self.plan_prefix.restype = ctypes.c_int
        self.min_query = 64 if self.plan_prefix is not None else 512
        self.cpu_prefix = getattr(pacc.library, "rvv_pacc_attention_cpu_prefix", None)
        if self.cpu_prefix is not None:
            self.cpu_prefix.argtypes = [ctypes.c_int, ctypes.c_int]
            self.cpu_prefix.restype = ctypes.c_int
        self.packed_query_share = 0
        packed_share = getattr(
            pacc.library, "rvv_pacc_attention_cpu_share_with_packed_query", None
        )
        if tiled_kv and packed_share is not None:
            from vllm import _C

            cpu_library = ctypes.CDLL(_C.__file__)
            supports_q_pack = getattr(
                cpu_library, "cpu_attn_rvv_prefill_pack_available", None
            )
            if supports_q_pack is not None and supports_q_pack():
                share_for_paired_pv = getattr(
                    pacc.library, "rvv_pacc_attention_cpu_share_with_paired_pv", None
                )
                supports_paired_pv = getattr(
                    cpu_library, "cpu_attn_rvv_prefill_paired_pv_available", None
                )
                share = packed_share
                if (
                    share_for_paired_pv is not None
                    and supports_paired_pv is not None
                    and supports_paired_pv()
                ):
                    share = share_for_paired_pv
                share.argtypes = []
                share.restype = ctypes.c_int
                self.packed_query_share = share()
        submit.argtypes = [ctypes.c_void_p, ctypes.POINTER(_AttentionRequest)]
        submit.restype = ctypes.c_int
        wait.argtypes = [ctypes.c_void_p]
        wait.restype = ctypes.c_int

    def _plan(self, metadata: CPUAttentionMetadata) -> PACCPrefillSchedule | None:
        offsets = metadata.query_start_loc.tolist()
        lengths = metadata.seq_lens.tolist()
        query_lengths = [end - start for start, end in pairwise(offsets)]
        if (
            len(offsets) != len(lengths) + 1
            or not lengths
            or offsets[0] != 0
            or offsets[-1] != metadata.num_actual_tokens
            or any(q <= 0 or kv < q for q, kv in zip(query_lengths, lengths))
            or metadata.scheduler_metadata is None
            or not self.supports_prefill(metadata.scheduler_metadata)
        ):
            return None

        if self.plan_prefix is not None:
            hints = []
            for i, (q, kv) in enumerate(zip(query_lengths, lengths)):
                if (kv - q) % _KV_ALIGNMENT == 0:
                    cut = self.plan_prefix(q, kv)
                    if cut >= 0:
                        hints.append((i, cut))
            if not hints:
                return None
            schedule = self._hinted_schedule(metadata, offsets, lengths, hints)
            if schedule is not None:
                return schedule

        return self._legacy_schedule(metadata, offsets, lengths, query_lengths)

    def _legacy_schedule(
        self,
        metadata: CPUAttentionMetadata,
        offsets: list[int],
        lengths: list[int],
        query_lengths: list[int],
    ) -> PACCPrefillSchedule | None:
        """Support older ABIs or CPU spans incompatible with the new plan."""
        work = [q * (2 * kv - q + 1) for q, kv in zip(query_lengths, lengths)]
        total_work = sum(work)
        eligible = [
            i
            for i, (q, kv) in enumerate(zip(query_lengths, lengths))
            if (kv - q) % _KV_ALIGNMENT == 0 and q >= 512 and work[i] >= 1024 * 1025
        ]
        if not eligible:
            return None
        if (
            self.tiled_kv
            and self.cpu_prefix is not None
            and self.plan_prefix is None
            and (len(eligible) > 1 or len(lengths) == 1)
        ):
            hints = [
                (i, self.cpu_prefix(query_lengths[i], lengths[i])) for i in eligible
            ]
            schedule = self._hinted_schedule(metadata, offsets, lengths, hints)
            if schedule is not None:
                return schedule

        # Old libraries or incompatible CPU spans keep the single launch.
        candidates = []
        for request in reversed(eligible):
            query_tokens = query_lengths[request]
            kv_tokens = lengths[request]
            cached_tokens = kv_tokens - query_tokens
            use_packed_split = (
                0 < self.packed_query_share < _WORK_SHARE_SCALE
                and len(lengths) == 1
                and cached_tokens >= 24576
                and query_tokens >= 2048
            )
            if use_packed_split:
                share = self.packed_query_share
            elif self.cpu_share_for_kv is None:
                share = (45 if self.cpu_share is None else self.cpu_share) * 10
            else:
                share = self.cpu_share_for_kv(kv_tokens) * 10
            if not 0 < share < _WORK_SHARE_SCALE:
                continue
            other_work = total_work - work[request]
            extent = work[request] - query_tokens
            device_share = _WORK_SHARE_SCALE - share
            cpu_extent = (
                share * extent - device_share * other_work
            ) // _WORK_SHARE_SCALE
            target = isqrt(cached_tokens * cached_tokens + max(0, cpu_extent))
            cut = (target - cached_tokens + _KV_ALIGNMENT // 2) // _KV_ALIGNMENT
            cut *= _KV_ALIGNMENT
            suffix_blocks = (query_tokens - cut + _KV_ALIGNMENT - 1) // _KV_ALIGNMENT
            tail = query_tokens % _KV_ALIGNMENT
            # Keep the two KV heads balanced over all four devices on long
            # single-request launches.
            if (
                self.tiled_kv
                and len(lengths) == 1
                and cached_tokens >= 8192
                and query_tokens >= 2048
                and cut > 0
                and suffix_blocks > 2
                and suffix_blocks % 2
                and (not use_packed_split or 0 < tail < _KV_ALIGNMENT // 2)
            ):
                cut += _KV_ALIGNMENT
            if cut >= query_tokens or (
                not cut and (self.cpu_share is None or len(lengths) == 1)
            ):
                continue
            cpu_work = other_work + cut * (2 * cached_tokens + cut + 1)
            cost = max(cpu_work / share, (total_work - cpu_work) / device_share)
            candidates.append((cost, request, cut))

        for _, request, cut in sorted(candidates, key=lambda candidate: candidate[0]):
            plan = self._split(metadata, offsets, lengths, request, cut)
            if plan is not None:
                return plan
        return None

    def _hinted_schedule(
        self,
        metadata: CPUAttentionMetadata,
        offsets: list[int],
        lengths: list[int],
        hints: list[tuple[int, int]],
    ) -> PACCPrefillSchedule | None:
        """Each launch owns a device suffix and its neighboring CPU rows.

        Keep short requests with the next eligible request. Any trailing
        requests run on the CPU during the final launch. Validate the entire
        schedule before submitting any work.
        """
        plans = []
        first = 0
        for request, cut in hints:
            q = offsets[request + 1] - offsets[request]
            if not (0 <= cut < q and cut % _KV_ALIGNMENT == 0):
                return None
            if not cut and self.plan_prefix is None:
                return None
            stop = request + 1 if request != hints[-1][0] else len(lengths)
            plan = self._split(metadata, offsets, lengths, request, cut, first, stop)
            if plan is None:
                return None
            plans.append(plan)
            first = stop
        return plans[0] if len(plans) == 1 else tuple(plans)

    def _split(
        self,
        metadata: CPUAttentionMetadata,
        offsets: list[int],
        lengths: list[int],
        request: int,
        cut: int,
        first: int = 0,
        stop: int | None = None,
    ) -> PACCPrefillPlan | None:
        if stop is None:
            stop = len(lengths)
        start = offsets[first]
        end = offsets[request + 1]
        begin = offsets[request] + cut
        cpu_spans = []
        if begin > start:
            prefix_end = request + int(cut > 0)
            prefix_offsets = [x - start for x in offsets[first : prefix_end + 1]]
            prefix_offsets[-1] = begin - start
            prefix_lengths = lengths[first:prefix_end]
            if cut:
                prefix_lengths[-1] -= end - begin
            cpu_spans.append(
                self._cpu_span(
                    metadata,
                    slice(start, begin),
                    slice(first, prefix_end),
                    prefix_offsets,
                    prefix_lengths,
                )
            )
        if end < offsets[stop]:
            cpu_spans.append(
                self._cpu_span(
                    metadata,
                    slice(end, offsets[stop]),
                    slice(request + 1, stop),
                    [offset - end for offset in offsets[request + 1 : stop + 1]],
                    lengths[request + 1 : stop],
                )
            )
        if not all(self.supports_prefill(span.scheduler) for span in cpu_spans):
            return None
        return PACCPrefillPlan(
            request, slice(begin, end), lengths[request], tuple(cpu_spans)
        )

    def _cpu_span(
        self,
        metadata: CPUAttentionMetadata,
        queries: slice,
        requests: slice,
        offsets: list[int],
        lengths: list[int],
    ) -> _CPUAttentionSpan:
        cpu_offsets = metadata.query_start_loc.new_tensor(offsets)
        seq_lens = metadata.seq_lens.new_tensor(lengths)
        # Mixed batches can leave a short CPU-only tail. Splitting that
        # tail introduces reduction items, rejecting the entire PACC plan.
        split_kv = envs.VLLM_CPU_ATTN_SPLIT_KV and len(metadata.seq_lens) == 1
        scheduler = ops.cpu_attn_get_scheduler_metadata(
            num_reqs=len(lengths),
            num_heads=16,
            num_kv_heads=2,
            head_dim=256,
            seq_lens=seq_lens,
            dtype=torch.bfloat16,
            query_start_loc=cpu_offsets,
            causal=True,
            sliding_window_size=-1,
            isa="rvv",
            enable_kv_split=split_kv,
            dynamic_causal=None,
            kv_cache_dtype="auto",
        )
        return _CPUAttentionSpan(
            queries, metadata.block_table[requests], cpu_offsets, seq_lens, scheduler
        )

    def run(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        metadata: CPUAttentionMetadata,
    ) -> bool:
        num_requests = metadata.seq_lens.numel()
        if (
            metadata.max_query_len < self.min_query
            or metadata.max_seq_len < 128
            or num_requests == 0
            or query.size(0) != metadata.num_actual_tokens
            or metadata.query_start_loc.numel() != num_requests + 1
            or metadata.dynamic_causal is not None
            or not metadata.causal
            or query.shape[1:] != (16, 256)
            or query.stride(-1) != 1
            or output.shape != query.shape
            or not output.is_contiguous()
            or key.shape != value.shape
            or key.size(1) != 2
            or key.size(3) != 256
            or key.size(2) % _KV_ALIGNMENT
            or key.stride() != value.stride()
            or key.stride()[2:] != (256, 1)
            or not all(t.dtype == torch.bfloat16 for t in (query, key, value, output))
            or metadata.block_table.dtype != torch.int32
            or metadata.block_table.stride(1) != 1
        ):
            return False
        schedule = metadata.pacc_prefill_plan
        if schedule is None:
            schedule = self._plan(metadata)
            if schedule is None:
                return False
            metadata.pacc_prefill_plan = schedule

        plans = schedule if isinstance(schedule, tuple) else (schedule,)
        with self.pacc.lock:
            for plan in plans:
                if not self._run_plan(plan, query, key, value, output, metadata):
                    return False
        calls = self.pacc.calls
        calls["pacc_hybrid_attention"] = calls.get("pacc_hybrid_attention", 0) + len(
            plans
        )
        return True

    def _run_plan(
        self,
        plan: PACCPrefillPlan,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        metadata: CPUAttentionMetadata,
    ) -> bool:
        # A successful submit owns the shared device workspace until wait.
        request = _AttentionRequest(
            query[plan.queries].data_ptr(),
            key.data_ptr(),
            value.data_ptr(),
            output[plan.queries].data_ptr(),
            metadata.block_table[plan.request].data_ptr(),
            query.stride(0),
            query.stride(1),
            key.stride(0),
            key.stride(1),
            plan.queries.stop - plan.queries.start,
            plan.kv_tokens,
            key.size(2),
        )
        if self.submit(self.pacc.devices, ctypes.byref(request)) != 0:
            return False
        try:
            for span in plan.cpu_spans:
                ops.cpu_attention_with_kv_cache(
                    query=query[span.queries],
                    key_cache=key,
                    value_cache=value,
                    output=output[span.queries],
                    query_start_loc=span.offsets,
                    seq_lens=span.seq_lens,
                    scale=_QUERY_SCALE,
                    causal=True,
                    alibi_slopes=None,
                    sliding_window=-1,
                    block_table=span.pages,
                    softcap=0,
                    scheduler_metadata=span.scheduler,
                    s_aux=None,
                    tiled_kv=self.tiled_kv,
                )
        finally:
            status = self.wait(self.pacc.devices)
        return status == 0


def _tiled_kv_submit(cpu_ops, library, *, kv_transfer: bool, dtype: torch.dtype):
    """Use private BF16 pages only when both libraries agree on the V layout."""
    if kv_transfer or dtype != torch.bfloat16:
        return None, 0

    get_width = getattr(cpu_ops, "cpu_attn_tiled_kv_value_width", None)
    if get_width is not None:
        # A new CPU library can explicitly disable tiling or report a width
        # unknown to this worker. Never reinterpret either case as legacy V128.
        width = get_width()
    else:
        legacy = getattr(cpu_ops, "cpu_attn_supports_tiled_kv", None)
        width = 128 if legacy is not None and legacy() else 0

    if width == 32:
        symbol = "rvv_pacc_attention_submit_tiled_kv_v32"
    elif width == 128:
        symbol = "rvv_pacc_attention_submit_tiled_kv"
    else:
        return None, 0
    submit = getattr(library, symbol, None)
    return (submit, width) if submit is not None else (None, 0)


@contextmanager
def pacc_attention_dispatch(pacc: "PACCLinearBackend", vllm_config: "VllmConfig"):
    submit = getattr(pacc.library, "rvv_pacc_attention_submit", None)
    wait = getattr(pacc.library, "rvv_pacc_attention_wait", None)
    supports_prefill = getattr(torch.ops._C, "cpu_attn_supports_pacc_prefill", None)
    if submit is None or wait is None or supports_prefill is None:
        logger.info("The loaded libraries do not provide PACC prefill attention")
        yield
        return

    tiled_submit, value_width = _tiled_kv_submit(
        torch.ops._C,
        pacc.library,
        kv_transfer=vllm_config.kv_transfer_config is not None,
        dtype=vllm_config.model_config.dtype,
    )
    tiled_kv = tiled_submit is not None
    backend = PACCAttentionBackend(
        pacc, tiled_submit if tiled_kv else submit, wait, supports_prefill, tiled_kv
    )
    layers = get_layers_from_vllm_config(vllm_config, Attention)
    attached = []
    for layer in layers.values():
        impl = layer.impl
        if (
            isinstance(impl, CPUAttentionBackendImpl)
            and impl.attn_type == AttentionType.DECODER
            and impl.num_heads == 16
            and impl.num_kv_heads == 2
            and impl.head_size == 256
            and impl.scale == _QUERY_SCALE
            and impl.sliding_window == -1
            and impl.logits_soft_cap == 0
            and impl.alibi_slopes is None
            and impl.sinks is None
            and impl.kv_cache_dtype in ("auto", "bfloat16")
        ):
            impl.pacc_prefill = backend
            impl.tiled_kv = tiled_kv
            attached.append(impl)
    try:
        logger.info(
            "P870 and PACC prefill attention enabled for %d layers", len(attached)
        )
        if tiled_kv and attached:
            logger.info(
                "Using tiled RVV KV pages for %d layers (V%d)",
                len(attached),
                value_width,
            )
        yield
    finally:
        for impl in attached:
            impl.pacc_prefill = None
            impl.tiled_kv = False
