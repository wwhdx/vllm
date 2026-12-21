# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU/RVV native MTP speculator for Qwen3.6 BF16.

The first implementation keeps a single-layer MTP draft model on the CPU,
shares the target embedding/LM head, and owns an independent contiguous
full-attention KV buffer.  State rollback is handled by truncating the draft
KV length; the target GDN state uses the two-position kernel's rollback slot.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.v1.outputs import DraftTokenIds

logger = init_logger(__name__)

_DRAFT_SEGMENTS = frozenset({"mtp", "draft", "draft_model", "eagle", "eagle_head"})


def is_greedy_mtp_sampling_params(sampling_params: Any) -> bool:
    """First-stage MTP only verifies pure greedy text requests."""
    if sampling_params is None:
        return False
    if float(getattr(sampling_params, "temperature", 1.0)) != 0.0:
        return False
    if getattr(sampling_params, "logprobs", None) is not None:
        return False
    if getattr(sampling_params, "prompt_logprobs", None) is not None:
        return False
    if getattr(sampling_params, "prompt_logprob_token_ids", None) is not None:
        return False
    if getattr(sampling_params, "logprob_token_ids", None) is not None:
        return False
    if getattr(sampling_params, "structured_outputs", None) is not None:
        return False
    if getattr(sampling_params, "logit_bias", None):
        return False
    if getattr(sampling_params, "bad_words", None):
        return False
    if getattr(sampling_params, "_bad_words_token_ids", None):
        return False
    if getattr(sampling_params, "allowed_token_ids", None):
        return False
    if getattr(sampling_params, "repetition_penalty", 1.0) != 1.0:
        return False
    if getattr(sampling_params, "frequency_penalty", 0.0) != 0.0:
        return False
    if getattr(sampling_params, "presence_penalty", 0.0) != 0.0:
        return False
    if getattr(sampling_params, "trace_decode_token_ids", None) is not None:
        return False
    return not getattr(sampling_params, "watermarking", False)


class MTPAdaptiveController:
    """Lightweight production guard for MTP verification.

    Charge each decode batch for target verification and its draft, then
    credit the ordinary decode time saved by accepted tokens. Compare only
    with ordinary steps at the same request width.
    """

    def __init__(
        self,
        *,
        baseline_window: int = 8,
        acceptance_window: int = 4,
        acceptance_threshold: float = 0.25,
        min_remaining_tokens: int = 9,
        cooldown_steps: int = 4,
        single_request_threshold: float = 0.65,
        batch8_threshold: float = 0.90,
        cost_limit_normal_steps: float = 1.0,
        enabled: bool = True,
    ) -> None:
        self.baseline_window = baseline_window
        self.acceptance_window = acceptance_window
        self.acceptance_threshold = acceptance_threshold
        self.min_remaining_tokens = min_remaining_tokens
        self.cooldown_steps = cooldown_steps
        self.single_request_threshold = single_request_threshold
        self.batch8_threshold = batch8_threshold
        self.cost_limit_normal_steps = cost_limit_normal_steps
        self.enabled = enabled
        self.disabled = not enabled
        self.disabled_reason: str | None = None if enabled else "disabled"
        self.normal_step_ms: deque[float] = deque(maxlen=baseline_window)
        self._normal_by_width: dict[int, deque[float]] = {}
        self._loss_by_width_ms: dict[int, float] = {}
        self.draft_step_ms: deque[float] = deque(maxlen=baseline_window)
        self.verify_step_ms: deque[float] = deque(maxlen=baseline_window)
        self.verify_extra_ms: deque[float] = deque(maxlen=baseline_window)
        self.acceptance_history: deque[tuple[int, int]] = deque(
            maxlen=acceptance_window
        )
        self.draft_proposed = 0
        self.draft_accepted = 0
        self.draft_rejected = 0
        self._normal_steps_since_disable = 0
        self.metrics: dict[str, Any] = {
            "draft_proposed": 0,
            "draft_accepted": 0,
            "draft_rejected": 0,
            "mtp_disabled_reason": self.disabled_reason,
            "normal_step_ms": self.normal_step_ms,
            "draft_step_ms": self.draft_step_ms,
            "verify_step_ms": self.verify_step_ms,
            "verify_extra_ms": self.verify_extra_ms,
        }

    def profit_threshold(self, active_requests: int) -> float:
        if active_requests <= 1:
            return self.single_request_threshold
        if active_requests >= 8:
            return self.batch8_threshold
        fraction = (active_requests - 1) / 7.0
        return self.single_request_threshold + fraction * (
            self.batch8_threshold - self.single_request_threshold
        )

    def meets_profit_threshold(
        self, active_requests: int, acceptance_rate: float
    ) -> bool:
        return acceptance_rate >= self.profit_threshold(active_requests)

    def should_initialize(self, remaining_tokens: int) -> bool:
        return self.enabled and int(remaining_tokens) >= self.min_remaining_tokens

    def note_short_output_skip(self) -> None:
        self.metrics["short_output_skips"] = (
            self.metrics.get("short_output_skips", 0) + 1
        )

    def _baseline_ms(self, active_requests: int | None = None) -> float | None:
        samples = (
            self.normal_step_ms
            if active_requests is None
            else self._normal_by_width.get(active_requests)
        )
        return float(np.median(samples)) if samples else None

    def note_normal_step(
        self,
        duration_s: float | None = None,
        *,
        duration_ms: float | None = None,
        active_requests: int = 1,
    ) -> None:
        if duration_ms is None:
            duration_ms = 0.0 if duration_s is None else duration_s * 1000.0
        self.normal_step_ms.append(float(duration_ms))
        baseline = self._normal_by_width.get(active_requests)
        if baseline is None:
            baseline = self._normal_by_width[active_requests] = deque(
                maxlen=self.baseline_window
            )
        baseline.append(float(duration_ms))
        if self.disabled:
            self._normal_steps_since_disable += 1
            if self._normal_steps_since_disable >= self.cooldown_steps:
                self.enable(reason="cooldown")

    def note_draft_step(
        self, duration_s: float | None = None, *, duration_ms: float | None = None
    ) -> None:
        if duration_ms is None:
            duration_ms = 0.0 if duration_s is None else duration_s * 1000.0
        self.draft_step_ms.append(float(duration_ms))

    def note_verify_step(
        self, duration_s: float | None = None, *, duration_ms: float | None = None
    ) -> None:
        if duration_ms is None:
            duration_ms = 0.0 if duration_s is None else duration_s * 1000.0
        self.verify_step_ms.append(float(duration_ms))

    def record_verification(
        self,
        proposed: int = 0,
        accepted: int = 0,
        *,
        verify_time_s: float | None = None,
        verify_time_ms: float | None = None,
        draft_time_s: float | None = None,
        draft_time_ms: float | None = None,
        active_requests: int = 1,
    ) -> None:
        proposed = max(int(proposed), 0)
        accepted = max(0, min(int(accepted), proposed))
        self.draft_proposed += proposed
        self.draft_accepted += accepted
        self.draft_rejected += proposed - accepted
        self.metrics["draft_proposed"] = self.draft_proposed
        self.metrics["draft_accepted"] = self.draft_accepted
        self.metrics["draft_rejected"] = self.draft_rejected
        if proposed:
            self.acceptance_history.append((proposed, accepted))
        if verify_time_s is not None or verify_time_ms is not None:
            self.note_verify_step(verify_time_s, duration_ms=verify_time_ms)
        if proposed == 0:
            return
        if self.disabled:
            return
        window_proposed = sum(item[0] for item in self.acceptance_history)
        window_accepted = sum(item[1] for item in self.acceptance_history)
        if (
            len(self.acceptance_history) >= self.acceptance_window
            and window_proposed > 0
            and window_accepted / window_proposed <= self.acceptance_threshold
        ):
            self.disable("low_acceptance")
            return
        baseline = self._baseline_ms(active_requests)
        if (
            not baseline
            or not self.verify_step_ms
            or (verify_time_s is None and verify_time_ms is None)
        ):
            return
        draft_ms = (
            draft_time_ms if draft_time_ms is not None else (draft_time_s or 0) * 1000
        )
        saved = baseline * (1 + accepted / active_requests)
        extra = self.verify_step_ms[-1] + draft_ms - saved
        self.verify_extra_ms.append(extra)
        loss = max(0.0, self._loss_by_width_ms.get(active_requests, 0.0) + extra)
        self._loss_by_width_ms[active_requests] = loss
        if loss > self.cost_limit_normal_steps * baseline:
            self.disable("cost_exceeded")

    # Intuitive aliases used by callers/tests.
    record_step = record_verification

    def disable(self, reason: str = "disabled") -> None:
        if self.disabled:
            return
        self.disabled = True
        self.disabled_reason = reason
        self.metrics["mtp_disabled_reason"] = reason
        self._normal_steps_since_disable = 0
        logger.info("MTP disabled: %s", reason)

    def enable(self, reason: str | None = None) -> None:
        self.disabled = False
        self.disabled_reason = None
        self.metrics["mtp_disabled_reason"] = None
        self._normal_steps_since_disable = 0
        self._loss_by_width_ms.clear()
        self.acceptance_history.clear()
        if reason is not None:
            self.metrics["last_enable_reason"] = reason

    def should_propose(
        self, active_requests: int = 1, *, require_baseline: bool = False
    ) -> bool:
        return (
            self.enabled
            and not self.disabled
            and (
                not require_baseline
                or active_requests in self._normal_by_width
                or math.isinf(self.cost_limit_normal_steps)
            )
        )

    def snapshot(self) -> dict[str, Any]:
        window_proposed = sum(item[0] for item in self.acceptance_history)
        window_accepted = sum(item[1] for item in self.acceptance_history)
        acceptance_rate = window_accepted / window_proposed if window_proposed else None
        baseline = self._baseline_ms()
        return {
            "draft_proposed": self.draft_proposed,
            "draft_accepted": self.draft_accepted,
            "draft_rejected": self.draft_rejected,
            "mtp_disabled_reason": self.disabled_reason,
            "disabled": self.disabled,
            "acceptance_rate": acceptance_rate,
            "baseline_step_ms": baseline,
            "draft_step_ms_median": (
                float(np.median(self.draft_step_ms)) if self.draft_step_ms else None
            ),
            "verify_step_ms_median": (
                float(np.median(self.verify_step_ms)) if self.verify_step_ms else None
            ),
            "verify_extra_ms": (
                float(np.median(self.verify_extra_ms)) if self.verify_extra_ms else None
            ),
            "short_output_skips": int(self.metrics.get("short_output_skips", 0)),
        }


class DraftKVCache:
    """Independent contiguous full-attention KV buffer for the one MTP layer.

    Storage is allocated lazily per request slot so idle request slots do not
    reserve ``max_model_len`` KV.  Rejecting a draft truncates the length; the
    next proposal overwrites the rejected positions.
    """

    def __init__(
        self,
        *,
        max_num_slots: int,
        max_model_len: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        self.max_num_slots = max_num_slots
        self.max_model_len = max_model_len
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)
        self._keys: dict[int, torch.Tensor] = {}
        self._values: dict[int, torch.Tensor] = {}
        self.lengths = np.zeros(max_num_slots, dtype=np.int32)

    def _allocate(self, slot: int) -> None:
        if slot in self._keys:
            return
        shape = (self.max_model_len, self.num_kv_heads, self.head_dim)
        self._keys[slot] = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self._values[slot] = torch.zeros(shape, dtype=self.dtype, device=self.device)

    def has_slot(self, slot: int) -> bool:
        return slot in self._keys

    def ensure_slot(self, slot: int) -> None:
        self._allocate(slot)

    def write(
        self,
        slot: int,
        positions: Sequence[int] | torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        self._allocate(slot)
        pos = torch.as_tensor(positions, dtype=torch.int64, device=self.device)
        if pos.ndim != 1 or pos.numel() == 0:
            raise ValueError("positions must be a non-empty 1-D sequence")
        if int(pos.min()) < 0 or int(pos.max()) >= self.max_model_len:
            raise ValueError("draft KV position out of range")
        key_cache = self._keys[slot]
        value_cache = self._values[slot]
        key_cache[pos] = keys.to(dtype=key_cache.dtype, device=key_cache.device)
        value_cache[pos] = values.to(dtype=value_cache.dtype, device=value_cache.device)
        new_length = int(pos.max()) + 1
        if new_length > int(self.lengths[slot]):
            self.lengths[slot] = new_length

    def key_value(self, slot: int, length: int | None = None):
        key = self._keys[slot]
        value = self._values[slot]
        if length is None:
            length = int(self.lengths[slot])
        return key[:length], value[:length]

    def truncate(self, slot: int, length: int) -> None:
        if length < 0 or length > self.max_model_len:
            raise ValueError("invalid draft KV length")
        if int(self.lengths[slot]) < length and slot not in self._keys:
            raise KeyError(slot)
        self.lengths[slot] = min(int(self.lengths[slot]), int(length))

    def set_length(self, slot: int, length: int) -> None:
        if length < 0 or length > self.max_model_len:
            raise ValueError("invalid draft KV length")
        self.lengths[slot] = int(length)

    def remove(self, slot: int) -> None:
        self._keys.pop(slot, None)
        self._values.pop(slot, None)
        if 0 <= slot < len(self.lengths):
            self.lengths[slot] = 0

    @property
    def memory_bytes(self) -> int:
        element_size = torch.empty((), dtype=self.dtype).element_size()
        per_token = 2 * self.num_kv_heads * self.head_dim * element_size
        return int(self.lengths.astype(np.int64).sum()) * per_token

    @property
    def allocated_bytes(self) -> int:
        element_size = torch.empty((), dtype=self.dtype).element_size()
        per_token = 2 * self.num_kv_heads * self.head_dim * element_size
        return len(self._keys) * self.max_model_len * per_token

    def clear(self) -> None:
        self._keys.clear()
        self._values.clear()
        self.lengths.fill(0)


@dataclass
class _MTPRequestState:
    req_id: str
    req_idx: int
    eligible: bool
    draft_initialized: bool = False
    skip_initialization: bool = False
    prefill_hidden: list[torch.Tensor] = field(default_factory=list)
    prefill_positions: list[torch.Tensor] = field(default_factory=list)
    proposed: int = 0
    accepted: int = 0
    rejected: int = 0


@dataclass
class DraftStepContext:
    """Per-row attention context consumed by the draft attention shim."""

    row_slots: list[int]
    row_positions: list[int]
    query_rows: list[int] | None = None


@dataclass
class _StagedStep:
    hidden_states: torch.Tensor
    input_ids_np: np.ndarray
    positions: torch.Tensor
    query_start_loc_np: np.ndarray
    num_scheduled_tokens_np: np.ndarray
    idx_mapping_np: np.ndarray
    req_ids: tuple[str, ...]
    num_sampled_np: np.ndarray
    num_rejected_np: np.ndarray
    seq_lens_np: np.ndarray
    prefill_len_np: np.ndarray
    num_computed_prefill_tokens_np: np.ndarray
    draft_tokens_per_req: np.ndarray | None


def _slice_model_positions(
    positions: torch.Tensor, indices: Sequence[int] | torch.Tensor
) -> torch.Tensor:
    idx = torch.as_tensor(indices, dtype=torch.int64, device=positions.device)
    if positions.ndim == 1:
        return positions.index_select(0, idx)
    if positions.ndim == 2:
        # M-RoPE positions have shape [num_dims, num_tokens].
        return positions.index_select(1, idx)
    return positions


def _positions_for_rows(
    positions: torch.Tensor, row_indices: Sequence[int]
) -> torch.Tensor:
    return _slice_model_positions(positions, row_indices)


class RVVMtpSpeculator:
    """Synchronous CPU MTP speculator (one draft token per target step)."""

    def __init__(
        self,
        runner: Any = None,
        vllm_config: Any = None,
        device: torch.device | str | None = None,
        *,
        draft_model: torch.nn.Module | None = None,
        controller: MTPAdaptiveController | None = None,
        draft_model_factory: Callable[[], torch.nn.Module] | None = None,
    ) -> None:
        if vllm_config is None and runner is not None:
            vllm_config = runner.vllm_config
        if vllm_config is None:
            raise ValueError("RVVMtpSpeculator requires a vllm_config")
        self.runner = runner
        self.vllm_config = vllm_config
        self.device = torch.device(device or getattr(runner, "device", "cpu"))
        self.speculative_config = vllm_config.speculative_config
        self.num_speculative_tokens = (
            self.speculative_config.num_speculative_tokens
            if self.speculative_config is not None
            and self.speculative_config.num_speculative_tokens is not None
            else 1
        )
        if self.num_speculative_tokens != 1:
            raise ValueError("CPU MTP first stage supports one draft token")
        self.controller = controller or MTPAdaptiveController()
        self.model: torch.nn.Module | None = draft_model
        self._draft_vllm_config = None
        self._draft_model_factory = draft_model_factory
        self._requests: dict[str, _MTPRequestState] = {}
        self._staged_step: _StagedStep | None = None
        self._attention_context: DraftStepContext | None = None
        self._draft_kv: DraftKVCache | None = None
        self._draft_scorer: Callable[[torch.Tensor], torch.Tensor] | None = None
        self._patched_attention = False
        self._proposal_time_s: float | None = None
        self._dtype = getattr(self.vllm_config.model_config, "dtype", torch.bfloat16)
        self._hidden_size = 2048

    # ------------------------------------------------------------------
    # Model and KV setup
    # ------------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return self.controller.enabled

    def load_model(self, target_model: torch.nn.Module | None = None) -> None:
        if self.model is None and self._draft_model_factory is not None:
            self.model = self._draft_model_factory()
        if self.model is None:
            self.model = self._load_draft_model(target_model)
        assert self.model is not None
        if target_model is None and self.runner is not None:
            target_model = getattr(self.runner, "model", None)
        if target_model is not None:
            self._share_target_weights(target_model)
        self._install_draft_attention(self.model)
        try:
            self._dtype = next(self.model.parameters()).dtype
        except (StopIteration, AttributeError):
            self._dtype = getattr(
                self.vllm_config.model_config, "dtype", torch.bfloat16
            )
        self._hidden_size = int(
            getattr(
                getattr(self.vllm_config.model_config, "hf_text_config", None),
                "hidden_size",
                2048,
            )
            or 2048
        )
        self._initialize_draft_kv()
        if self.runner is not None:
            self._draft_scorer = getattr(self.runner, "greedy_lm_head_project", None)

    def _load_draft_model(self, target_model: torch.nn.Module | None):
        from vllm.compilation.backends import set_model_tag
        from vllm.config import replace, set_current_vllm_config
        from vllm.model_executor.model_loader import get_model
        from vllm.model_executor.model_loader.utils import get_draft_load_config

        spec = self.speculative_config
        if spec is None or spec.method != "mtp":
            raise ValueError("RVVMtpSpeculator requires speculative method='mtp'")
        draft_model_config = getattr(spec, "draft_model_config", None)
        draft_parallel_config = spec.draft_parallel_config
        if draft_model_config is None or draft_parallel_config is None:
            raise ValueError("MTP draft model and parallel configs are required")
        target_config = spec.apply_draft_overrides(self.vllm_config)
        draft_vllm_config = replace(
            target_config,
            model_config=draft_model_config,
            quant_config=None,
            speculative_config=None,
            parallel_config=draft_parallel_config,
            compilation_config=replace(target_config.compilation_config),
        )
        from . import rvv_moe_codec

        # The draft owns its attention cache and its MoE forward context.
        with (
            set_current_vllm_config(draft_vllm_config),
            set_model_tag("draft_model"),
            rvv_moe_codec.draft_expert_encoding(enabled=False),
        ):
            draft = get_model(
                vllm_config=draft_vllm_config,
                load_config=get_draft_load_config(self.vllm_config),
            )
        self._draft_vllm_config = draft_vllm_config
        return draft

    def _share_target_weights(self, target_model: torch.nn.Module) -> None:
        assert self.model is not None
        target = target_model.get_language_model()
        self.model.model.embed_tokens = target.model.embed_tokens
        self.model.lm_head = target.lm_head

    def _initialize_draft_kv(self) -> None:
        if self._draft_kv is not None:
            return
        text = getattr(self.vllm_config.model_config, "hf_text_config", None)
        num_kv_heads = int(getattr(text, "num_key_value_heads", 2) or 2)
        head_dim = int(getattr(text, "head_dim", 256) or 256)
        max_num_reqs = int(
            getattr(self.runner, "max_num_reqs", 0)
            or getattr(self.vllm_config.scheduler_config, "max_num_seqs", 1)
        )
        max_model_len = int(
            getattr(self.runner, "max_model_len", None)
            or self.vllm_config.model_config.max_model_len
        )
        dtype = getattr(self.vllm_config.model_config, "dtype", torch.bfloat16)
        self._draft_kv = DraftKVCache(
            max_num_slots=max_num_reqs,
            max_model_len=max_model_len,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=self.device,
        )

    @property
    def draft_kv(self) -> DraftKVCache:
        if self._draft_kv is None:
            self._initialize_draft_kv()
        assert self._draft_kv is not None
        return self._draft_kv

    def _install_draft_attention(self, draft_model: torch.nn.Module) -> None:
        if self._patched_attention:
            return
        attn_modules = []
        try:
            from vllm.model_executor.layers.attention import Attention

            for name, module in draft_model.named_modules():
                if isinstance(module, Attention):
                    attn_modules.append((name, module))
        except Exception:
            attn_modules = []
        if not attn_modules:
            # Generic fallback for small test doubles: an attention-like module
            # with num_heads/num_kv_heads/head_size attributes.
            for name, module in draft_model.named_modules():
                if all(
                    hasattr(module, attr)
                    for attr in ("num_heads", "num_kv_heads", "head_size")
                ):
                    attn_modules.append((name, module))
        if not attn_modules:
            logger.warning("No draft attention module found for MTP speculator")
            return
        for _, attn in attn_modules:
            attn._mtp_speculator = self
            attn.__dict__["forward"] = self._make_draft_attention_forward(attn)
        self._patched_attention = True

    def _make_draft_attention_forward(self, attn: torch.nn.Module):
        speculator = self

        def draft_attention_forward(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            output_shape: torch.Size | None = None,
            output_dtype: torch.dtype | None = None,
        ) -> torch.Tensor:
            del output_shape
            context = speculator._attention_context
            if context is None:
                raise RuntimeError("MTP draft attention called without row context")
            num_queries = query.shape[0]
            num_heads = attn.num_heads
            num_kv_heads = attn.num_kv_heads
            head_size = attn.head_size
            dtype = output_dtype or query.dtype
            k = key.reshape(-1, num_kv_heads, head_size)
            v = value.reshape_as(k)
            assert len(context.row_slots) == k.size(0)
            kv = speculator.draft_kv
            groups: dict[int, list[int]] = {}
            for row, slot in enumerate(context.row_slots):
                groups.setdefault(slot, []).append(row)
            # Write all current rows first so intra-batch causal attention can
            # read positions computed in the same call.
            for slot, rows in groups.items():
                row_pos = [context.row_positions[r] for r in rows]
                indices = torch.tensor(rows, device=query.device)
                kv.write(
                    slot,
                    row_pos,
                    k.index_select(0, indices),
                    v.index_select(0, indices),
                )
            output = query.new_empty((num_queries, num_heads, head_size), dtype=dtype)
            if not num_queries:
                return output.flatten(1)

            query_rows = context.query_rows
            if query_rows is None:
                query_rows = list(range(num_queries))
            query_groups: dict[int, list[tuple[int, int]]] = {}
            for out_row, token_row in enumerate(query_rows):
                slot = context.row_slots[token_row]
                query_groups.setdefault(slot, []).append(
                    (out_row, context.row_positions[token_row])
                )
            scale = 1.0 / math.sqrt(float(head_size))
            heads_per_kv = num_heads // num_kv_heads
            q = query.reshape(num_queries, num_kv_heads, heads_per_kv, head_size)
            for slot, queries in query_groups.items():
                out_rows, positions = zip(*queries, strict=True)
                max_pos = max(positions)
                key_cache, value_cache = kv.key_value(slot, max_pos + 1)
                k_h = key_cache.transpose(0, 1).float()
                v_h = value_cache.transpose(0, 1).float()
                for start in range(0, len(queries), 128):
                    indices = torch.tensor(
                        out_rows[start : start + 128], device=q.device
                    )
                    q_chunk = q.index_select(0, indices).transpose(0, 1).float()
                    scores = torch.bmm(q_chunk.flatten(1, 2), k_h.transpose(1, 2))
                    scores = scores.view(num_kv_heads, -1, heads_per_kv, max_pos + 1)
                    scores.mul_(scale)
                    if len(queries) > 1:
                        q_pos = torch.tensor(
                            positions[start : start + 128], device=q.device
                        )
                        k_pos = torch.arange(max_pos + 1, device=q.device)
                        scores.masked_fill_(k_pos > q_pos[:, None, None], float("-inf"))
                    probs = scores.softmax(dim=-1).flatten(1, 2)
                    result = torch.bmm(probs, v_h)
                    result = result.view(num_kv_heads, -1, heads_per_kv, head_size)
                    result = result.transpose(0, 1).reshape(-1, num_heads, head_size)
                    output.index_copy_(0, indices, result.to(dtype))
            return output.flatten(1)

        return draft_attention_forward

    # ------------------------------------------------------------------
    # Request lifecycle and adaptive accounting
    # ------------------------------------------------------------------
    def add_request(
        self,
        req_id: str,
        req_idx: int,
        sampling_params: Any = None,
    ) -> None:
        eligible = is_greedy_mtp_sampling_params(sampling_params)
        self._requests[req_id] = _MTPRequestState(
            req_id=req_id, req_idx=int(req_idx), eligible=eligible
        )

    def remove_request(self, req_id: str) -> None:
        state = self._requests.pop(req_id, None)
        if self._staged_step is not None and req_id in self._staged_step.req_ids:
            self._staged_step = None
        if state is not None:
            self.draft_kv.remove(state.req_idx)

    def _state_for(self, req_id: str, req_idx: int) -> _MTPRequestState:
        state = self._requests.get(req_id)
        if state is None:
            state = _MTPRequestState(req_id=req_id, req_idx=int(req_idx), eligible=True)
            self._requests[req_id] = state
        return state

    def remaining_output_tokens(self, req_idx: int) -> int:
        req_states = getattr(self.runner, "req_states", None)
        if req_states is None:
            return 10**9
        try:
            return int(
                int(req_states.max_seq_len[req_idx])
                - int(req_states.total_len[req_idx])
            )
        except Exception:
            return 10**9

    # ------------------------------------------------------------------
    # Draft proposal
    # ------------------------------------------------------------------
    def stage_step(
        self,
        *,
        hidden_states: torch.Tensor,
        input_batch: Any,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        positions: torch.Tensor | None = None,
        req_states: Any = None,
    ) -> None:
        """Capture the target step for a deferred proposal in post-step."""
        if hidden_states is None or not self.controller.enabled:
            return
        req_states = req_states or getattr(self.runner, "req_states", None)
        positions = positions if positions is not None else input_batch.positions
        query_start_loc_np = np.asarray(
            input_batch.query_start_loc_np, dtype=np.int64
        ).copy()
        num_scheduled_tokens_np = np.asarray(
            input_batch.num_scheduled_tokens, dtype=np.int64
        ).copy()
        idx_mapping_np = np.asarray(input_batch.idx_mapping_np, dtype=np.int64).copy()
        num_sampled_np = num_sampled.detach().cpu().numpy().copy()
        num_rejected_np = num_rejected.detach().cpu().numpy().copy()
        seq_lens_np = input_batch.seq_lens.detach().cpu().numpy().copy()
        prefill_len_np = (
            np.asarray(input_batch.prefill_len_np, dtype=np.int64).copy()
            if getattr(input_batch, "prefill_len_np", None) is not None
            else np.zeros(len(input_batch.req_ids), dtype=np.int64)
        )
        num_computed_prefill_np = np.asarray(
            input_batch.num_computed_prefill_tokens_np, dtype=np.int64
        ).copy()
        draft_tokens_per_req = getattr(input_batch, "num_draft_tokens_per_req", None)
        if draft_tokens_per_req is not None:
            draft_tokens_per_req = np.asarray(draft_tokens_per_req, dtype=np.int64)
        self._staged_step = _StagedStep(
            hidden_states=hidden_states.detach(),
            input_ids_np=input_batch.input_ids.detach().cpu().numpy().copy(),
            positions=positions.detach(),
            query_start_loc_np=query_start_loc_np,
            num_scheduled_tokens_np=num_scheduled_tokens_np,
            idx_mapping_np=idx_mapping_np,
            req_ids=tuple(input_batch.req_ids),
            num_sampled_np=num_sampled_np,
            num_rejected_np=num_rejected_np,
            seq_lens_np=seq_lens_np,
            prefill_len_np=prefill_len_np,
            num_computed_prefill_tokens_np=num_computed_prefill_np,
            draft_tokens_per_req=draft_tokens_per_req,
        )

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        staged = self._staged_step
        self._staged_step = None
        return self._propose_staged(staged) if staged is not None else None

    def _run_draft_forward(
        self,
        *,
        row_slots: list[int],
        row_positions: list[int],
        input_ids: list[int],
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        score_rows: list[int],
    ) -> torch.Tensor:
        assert self.model is not None
        device = hidden_states.device
        input_ids_t = torch.tensor(input_ids, dtype=torch.int64, device=device)
        positions_t = positions.to(device=device)
        hidden_t = hidden_states.to(
            dtype=getattr(self, "_dtype", torch.bfloat16), device=device
        )
        indices = torch.tensor(score_rows, dtype=torch.int64, device=device)
        # The single MTP layer needs every committed KV row, but only the last
        # row per proposing request needs attention, MoE, or final RMSNorm.
        compact = self._draft_vllm_config is not None and len(score_rows) < len(
            input_ids
        )
        self._attention_context = DraftStepContext(
            row_slots, row_positions, score_rows if compact else None
        )
        try:
            from vllm.forward_context import set_forward_context

            if self._draft_vllm_config is not None:
                ctx = set_forward_context(
                    None, self._draft_vllm_config, num_tokens=hidden_t.shape[0]
                )
            else:
                ctx = nullcontext()
            with ctx:
                if compact:
                    return self._forward_draft_queries(
                        input_ids_t, positions_t, hidden_t, indices
                    )
                output = self.model(
                    input_ids=input_ids_t,
                    positions=positions_t,
                    hidden_states=hidden_t,
                )
        finally:
            self._attention_context = None
        if isinstance(output, tuple):
            output = output[0]
        return output.index_select(0, indices)

    def _forward_draft_queries(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        assert self.model is not None
        draft = self.model.model
        layer = draft.layers[0]
        assert draft.num_mtp_layers == 1 and not layer.layer_scale
        assert not layer.use_attn_reduce_scatter_for_moe
        embed = draft.pre_fc_norm_embedding(draft.embed_input_ids(input_ids))
        hidden = draft.pre_fc_norm_hidden(target_hidden)
        residual = draft.fc(torch.cat((embed, hidden), dim=-1))
        hidden = layer.input_layernorm(residual)
        attention = layer.self_attn
        qkv, _ = attention.qkv_proj(hidden)
        q, k, v, gate = attention._project_qkv_gate(qkv, positions)
        attended = attention.attn(q.index_select(0, indices), k, v)
        if not indices.numel():
            return residual[:0]
        if gate is not None:
            assert not attention.use_fused_output_gate
            attended = attended * gate.index_select(0, indices).sigmoid()
        hidden, _ = attention.o_proj(attended)
        hidden, residual = layer.post_attention_layernorm(
            hidden, residual.index_select(0, indices)
        )
        hidden, _ = draft.norm(layer.mlp(hidden), residual)
        return hidden

    def _score_hidden(self, hidden_states: torch.Tensor) -> list[int]:
        scorer = self._draft_scorer or getattr(
            self.runner, "greedy_lm_head_project", None
        )
        if scorer is not None:
            tokens = scorer(hidden_states)
            if tokens is not None:
                if isinstance(tokens, torch.Tensor):
                    return [int(x) for x in tokens.reshape(-1).tolist()]
                return [int(x) for x in tokens]
        assert self.model is not None
        logits = self.model.compute_logits(hidden_states)
        if logits is None:
            return []
        safe = logits.masked_fill(logits.isnan(), float("-inf"))
        winners = safe.argmax(dim=-1)
        return [int(x) for x in winners.reshape(-1).tolist()]

    def _initialize_request_from_prefill(
        self, req_state: _MTPRequestState, staged: _StagedStep
    ) -> list[tuple[int, int, int, torch.Tensor, torch.Tensor, list[int]]]:
        """Return draft forward rows for the full prompt and clear buffers."""
        req_idx = req_state.req_idx
        req_states = getattr(self.runner, "req_states", None)
        if req_states is None or not req_state.prefill_hidden:
            return []
        if len(req_state.prefill_hidden) == 1:
            hidden = req_state.prefill_hidden[0]
            positions = req_state.prefill_positions[0]
        else:
            if staged.positions.ndim == 1:
                positions = torch.cat(req_state.prefill_positions, dim=0)
            else:
                positions = torch.cat(req_state.prefill_positions, dim=1)
            hidden = torch.cat(req_state.prefill_hidden, dim=0)
        prompt_len = hidden.shape[0]
        if prompt_len <= 0:
            return []
        try:
            tokens = req_states.all_token_ids[req_idx, : prompt_len + 1].tolist()
        except Exception:
            return []
        if len(tokens) < prompt_len + 1:
            return []
        # For prompt position p the MTP input token is the token at p+1.
        draft_input_ids = tokens[1 : prompt_len + 1]
        self.draft_kv.ensure_slot(req_idx)
        self.draft_kv.set_length(req_idx, 0)
        req_state.prefill_hidden.clear()
        req_state.prefill_positions.clear()
        return [(req_idx, 0, prompt_len - 1, hidden, positions, draft_input_ids)]

    def _propose_staged(self, staged: _StagedStep) -> DraftTokenIds | None:
        self._proposal_time_s = None
        if self.model is None or not self.controller.enabled:
            return None
        self._initialize_draft_kv()
        req_states = getattr(self.runner, "req_states", None)
        if req_states is None:
            return None
        remaining_by_row = [
            self.remaining_output_tokens(int(idx)) for idx in staged.idx_mapping_np
        ]
        live_requests = sum(remaining > 0 for remaining in remaining_by_row)
        if not live_requests:
            return None
        propose_for_width = self.controller.should_propose(
            live_requests, require_baseline=self._draft_vllm_config is not None
        )
        # Each entry: (slot, positions, input ids, hidden, positions tensor)
        batch_rows_slots: list[int] = []
        batch_rows_positions: list[int] = []
        batch_input_ids: list[int] = []
        batch_hidden: list[torch.Tensor] = []
        batch_positions: list[torch.Tensor] = []
        score_rows: list[tuple[str, _MTPRequestState, int]] = []
        proposed_now: dict[str, list[int]] = {}

        def add_rows(
            slot: int,
            row_positions: list[int],
            input_ids: list[int],
            hidden: torch.Tensor,
            positions: torch.Tensor,
            req_state: _MTPRequestState,
            propose: bool,
        ) -> None:
            if not input_ids:
                return
            start = len(batch_rows_slots)
            batch_rows_slots.extend([slot] * len(input_ids))
            batch_rows_positions.extend(row_positions)
            batch_input_ids.extend(input_ids)
            batch_hidden.append(hidden)
            batch_positions.append(positions)
            last_row = start + len(input_ids) - 1
            if propose:
                score_rows.append((req_state.req_id, req_state, last_row))

        for batch_row, req_id in enumerate(staged.req_ids):
            remaining = remaining_by_row[batch_row]
            if remaining <= 0:
                continue
            req_idx = int(staged.idx_mapping_np[batch_row])
            req_state = self._state_for(req_id, req_idx)
            req_state.req_idx = req_idx
            if not req_state.eligible:
                continue
            qstart = int(staged.query_start_loc_np[batch_row])
            qend = int(staged.query_start_loc_np[batch_row + 1])
            qlen = qend - qstart
            if qlen <= 0:
                continue
            prefill_len = int(staged.prefill_len_np[batch_row])
            seq_len = int(staged.seq_lens_np[batch_row])
            is_chunked_prefill = seq_len < prefill_len
            num_sampled = int(staged.num_sampled_np[batch_row])
            if not req_state.draft_initialized and not req_state.skip_initialization:
                if is_chunked_prefill or (num_sampled == 0 and seq_len <= prefill_len):
                    # Accumulate target prefill hidden states; draft KV is
                    # initialized only after the first token is produced.
                    prompt_rows = min(
                        qlen,
                        max(
                            prefill_len
                            - int(staged.num_computed_prefill_tokens_np[batch_row]),
                            0,
                        ),
                    )
                    if prompt_rows > 0:
                        rows = list(range(qstart, qstart + prompt_rows))
                        req_state.prefill_hidden.append(
                            staged.hidden_states.index_select(
                                0,
                                torch.tensor(rows, device=staged.hidden_states.device),
                            )
                        )
                        req_state.prefill_positions.append(
                            _positions_for_rows(staged.positions, rows)
                        )
                    continue
                if prefill_len > 0 and num_sampled > 0:
                    prompt_rows = min(
                        qlen,
                        max(
                            prefill_len
                            - int(staged.num_computed_prefill_tokens_np[batch_row]),
                            0,
                        ),
                    )
                    if prompt_rows > 0:
                        rows = list(range(qstart, qstart + prompt_rows))
                        req_state.prefill_hidden.append(
                            staged.hidden_states.index_select(
                                0,
                                torch.tensor(rows, device=staged.hidden_states.device),
                            )
                        )
                        req_state.prefill_positions.append(
                            _positions_for_rows(staged.positions, rows)
                        )
                    if not self.controller.should_initialize(remaining):
                        self.controller.note_short_output_skip()
                        req_state.skip_initialization = True
                        req_state.prefill_hidden.clear()
                        req_state.prefill_positions.clear()
                        continue
                    init = self._initialize_request_from_prefill(req_state, staged)
                    if not init:
                        continue
                    slot, _, last_row, hidden, positions, input_ids = init[0]
                    req_state.draft_initialized = True
                    self.draft_kv.set_length(slot, 0)
                    req_state.prefill_hidden.clear()
                    req_state.prefill_positions.clear()
                    add_rows(
                        slot,
                        list(range(len(input_ids))),
                        input_ids,
                        hidden,
                        positions,
                        req_state,
                        propose_for_width,
                    )
                    continue
                # A decode request whose draft KV was never initialized (e.g.
                # resumed or disabled before init) stays on the ordinary path.
                continue

            if not req_state.draft_initialized:
                continue
            active_rows = int(
                staged.num_scheduled_tokens_np[batch_row]
                - staged.num_rejected_np[batch_row]
            )
            active_rows = max(0, min(active_rows, qlen))
            if active_rows <= 0:
                continue
            rows = list(range(qstart, qstart + active_rows))
            positions = _positions_for_rows(staged.positions, rows)
            if positions.ndim == 1:
                row_positions = [int(x) for x in positions.tolist()]
            else:
                row_positions = [int(x) for x in positions[-1].tolist()]
            if row_positions and max(row_positions) >= self.draft_kv.max_model_len:
                continue
            if row_positions:
                first_pos = int(row_positions[0])
                if int(self.draft_kv.lengths[req_idx]) > first_pos:
                    self.draft_kv.truncate(req_idx, first_pos)
            last_sampled = int(req_states.last_sampled_tokens[req_idx, 0])
            input_ids = [
                int(staged.input_ids_np[rows[j + 1]]) for j in range(active_rows - 1)
            ]
            input_ids.append(last_sampled)
            hidden = staged.hidden_states.index_select(
                0, torch.tensor(rows, device=staged.hidden_states.device)
            )
            # Keep draft KV consistent across adaptive disable/re-enable.
            propose = (
                propose_for_width
                and remaining >= 2
                and not req_state.skip_initialization
            )
            add_rows(
                req_idx,
                row_positions,
                input_ids,
                hidden,
                positions,
                req_state,
                propose,
            )

        # Sending drafts for part of a batch takes it out of both native
        # decoder chains. Keep the draft KV current until all live rows can
        # verify together or the remaining ordinary rows finish.
        if len(score_rows) != live_requests:
            score_rows.clear()
        if not batch_input_ids:
            return None
        hidden_all = torch.cat(batch_hidden, dim=0)
        if staged.positions.ndim == 1:
            positions_all = torch.cat(batch_positions, dim=0)
        else:
            positions_all = torch.cat(batch_positions, dim=1)
        started = time.perf_counter()
        with torch.inference_mode():
            score_hidden = self._run_draft_forward(
                row_slots=batch_rows_slots,
                row_positions=batch_rows_positions,
                input_ids=batch_input_ids,
                hidden_states=hidden_all,
                positions=positions_all,
                score_rows=[row for _, _, row in score_rows],
            )
        if score_rows:
            tokens = self._score_hidden(score_hidden)
            if len(tokens) >= len(score_rows):
                for (req_id, req_state, _), token in zip(score_rows, tokens):
                    proposed_now[req_id] = [int(token)]
                    req_state.proposed += 1
        draft_time_s = time.perf_counter() - started
        self.controller.note_draft_step(draft_time_s)
        if not proposed_now:
            return None
        self._proposal_time_s = draft_time_s
        req_ids = list(proposed_now)
        return DraftTokenIds(req_ids, [proposed_now[req_id] for req_id in req_ids])

    def propose(self, staged: _StagedStep | None = None) -> DraftTokenIds | None:
        """Public synchronous proposal entry point (mostly for tests)."""
        if staged is not None:
            return self._propose_staged(staged)
        return self.take_draft_token_ids()

    # ------------------------------------------------------------------
    # Verification accounting / metrics / teardown
    # ------------------------------------------------------------------
    def record_verification_step(
        self,
        *,
        proposed: int,
        accepted: int,
        verify_time_s: float | None = None,
        verify_time_ms: float | None = None,
        draft_time_s: float | None = None,
        draft_time_ms: float | None = None,
        active_requests: int = 1,
    ) -> None:
        if draft_time_s is not None or draft_time_ms is not None:
            self.controller.note_draft_step(draft_time_s, duration_ms=draft_time_ms)
        self.controller.record_verification(
            proposed=proposed,
            accepted=accepted,
            verify_time_s=verify_time_s,
            verify_time_ms=verify_time_ms,
            draft_time_s=(
                draft_time_s if draft_time_s is not None else self._proposal_time_s
            ),
            draft_time_ms=draft_time_ms,
            active_requests=active_requests,
        )
        self._proposal_time_s = None

    def record_normal_step(
        self,
        duration_s: float | None = None,
        *,
        duration_ms: float | None = None,
        active_requests: int = 1,
    ) -> None:
        self.controller.note_normal_step(
            duration_s, duration_ms=duration_ms, active_requests=active_requests
        )

    def get_metrics(self) -> dict[str, Any]:
        metrics = self.controller.snapshot()
        metrics["draft_kv_bytes"] = (
            self._draft_kv.memory_bytes if self._draft_kv is not None else 0
        )
        metrics["draft_kv_allocated_bytes"] = (
            self._draft_kv.allocated_bytes if self._draft_kv is not None else 0
        )
        return metrics

    @property
    def metrics(self) -> dict[str, Any]:
        return self.get_metrics()

    def shutdown(self) -> None:
        self._staged_step = None
        self._requests.clear()
        if self._draft_kv is not None:
            self._draft_kv.clear()
        self.model = None
        self._draft_vllm_config = None

    def clear_draft_state(self, req_id: str) -> None:
        state = self._requests.get(req_id)
        if state is not None:
            state.draft_initialized = False
            state.prefill_hidden.clear()
            state.prefill_positions.clear()
            self.draft_kv.remove(state.req_idx)
