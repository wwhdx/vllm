# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFuncsByType,
    get_conv_copy_spec,
    get_temporal_copy_spec,
)
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.worker.cpu.block_table import CPUBlockTables
from vllm.v1.worker.cpu.encoder_cache import EncoderCache
from vllm.v1.worker.cpu.input_batch import InputBatch
from vllm.v1.worker.cpu.model_states.default import DefaultModelState
from vllm.v1.worker.cpu.model_states.interface import (
    ModelSpecificAttnMetadata,
)
from vllm.v1.worker.mamba_utils import (
    get_mamba_group_ids,
    get_mamba_groups,
    validate_mamba_state_copy_funcs,
)

MambaStateCopy = tuple[int, int, int]


def _get_mamba_spec(kv_cache_group: KVCacheGroupSpec, layer_name: str) -> MambaSpec:
    spec = kv_cache_group.kv_cache_spec
    if isinstance(spec, UniformTypeKVCacheSpecs):
        spec = spec.kv_cache_specs[layer_name]
    assert isinstance(spec, MambaSpec)
    return spec


class MambaHybridAttnMetadata(ModelSpecificAttnMetadata):
    """Per-step speculative metadata consumed by the GDN metadata builder."""

    def __init__(
        self,
        *,
        num_decode_draft_tokens: torch.Tensor,
        is_prefilling: torch.Tensor,
    ) -> None:
        self.num_decode_draft_tokens = num_decode_draft_tokens
        self.is_prefilling = is_prefilling

    def get_extra_common_attn_kwargs(
        self, kv_cache_group_id: int, num_reqs: int
    ) -> dict[str, Any]:
        return {"is_prefilling": self.is_prefilling[:num_reqs]}

    def get_extra_attn_kwargs(
        self, attn_metadata_builder: Any, num_reqs: int
    ) -> dict[str, Any]:
        if not getattr(attn_metadata_builder, "use_spec_decode", False):
            return {}
        drafts = self.num_decode_draft_tokens[:num_reqs]
        return {
            "num_accepted_tokens": torch.ones_like(drafts),
            "num_decode_draft_tokens_cpu": drafts,
            "spec_uses_fixed_slots": True,
        }


class MambaHybridModelState(DefaultModelState):
    """Model state for hybrid attention and recurrent CPU models."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self.cache_config = vllm_config.cache_config
        self._align_mode = self.cache_config.mamba_cache_mode == "align"
        self.copy_state_batch: Callable[[list[MambaStateCopy]], bool] | None = None
        self._block_tables: CPUBlockTables | None = None
        self._mamba_group_ids: list[int] = []
        self._mamba_spec: MambaSpec | None = None
        if self._align_mode:
            self._mamba_state_idx = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=self.device
            )
            self._mamba_state_copy_funcs: MambaStateCopyFuncsByType | None = None

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        if self._align_mode:
            mamba_block_size = self.cache_config.mamba_block_size
            assert mamba_block_size is not None
            self._mamba_state_idx[req_index] = (
                new_req_data.num_computed_tokens - 1
            ) // mamba_block_size

    def _get_mamba_group_info(
        self, kv_cache_config: KVCacheConfig
    ) -> tuple[list[int], MambaSpec]:
        if self._mamba_spec is None:
            mamba_groups = get_mamba_groups(kv_cache_config)
            mamba_spec = next(iter(mamba_groups))
            assert all(
                spec.block_size == mamba_spec.block_size
                and spec.num_speculative_blocks == mamba_spec.num_speculative_blocks
                and spec.mamba_cache_mode == mamba_spec.mamba_cache_mode
                for spec in mamba_groups
            ), "all mamba groups must share cache scheduling parameters"
            self._mamba_group_ids = get_mamba_group_ids(mamba_groups)
            self._mamba_spec = mamba_spec
        return self._mamba_group_ids, self._mamba_spec

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: CPUBlockTables
    ) -> None:
        self._block_tables = block_tables
        if self._align_mode or self.vllm_config.num_speculative_tokens:
            self._get_mamba_group_info(kv_cache_config)
        if self._align_mode and self._mamba_state_copy_funcs is None:
            mamba_groups = get_mamba_groups(kv_cache_config)
            mamba_types = {spec.mamba_type for spec in mamba_groups}
            copy_funcs = self.model.get_mamba_state_copy_funcs(mamba_types)
            validate_mamba_state_copy_funcs(mamba_groups, copy_funcs)
            self._mamba_state_copy_funcs = copy_funcs

    def preprocess_state(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        if not self._align_mode or input_batch.num_reqs == 0:
            return

        mamba_group_ids, mamba_spec = self._get_mamba_group_info(kv_cache_config)
        req_indices = input_batch.idx_mapping_np
        state_indices = self._mamba_state_idx.numpy()
        previous_state_indices = state_indices[req_indices]
        # Input preparation already includes this step's tokens in the lengths.
        computed_after = input_batch.seq_lens.numpy()
        current_state_indices = (computed_after - 1) // mamba_spec.block_size
        state_indices[req_indices] = current_state_indices

        crossed_rows = np.flatnonzero(
            (previous_state_indices >= 0)
            & (previous_state_indices != current_state_indices)
        )
        if crossed_rows.size == 0:
            return

        copy_funcs_by_type = self._mamba_state_copy_funcs
        assert copy_funcs_by_type is not None
        batch_copy = self.copy_state_batch
        if batch_copy is not None and any(
            func not in (get_conv_copy_spec, get_temporal_copy_spec)
            for funcs in copy_funcs_by_type.values()
            for func in funcs
        ):
            batch_copy = None
        pending: list[MambaStateCopy] = []
        forward_context = self.vllm_config.compilation_config.static_forward_context
        for batch_idx in crossed_rows.tolist():
            src_col = int(previous_state_indices[batch_idx])
            dst_col = int(current_state_indices[batch_idx])
            for group_id in mamba_group_ids:
                kv_cache_group = kv_cache_config.kv_cache_groups[group_id]
                block_ids = block_tables[group_id][batch_idx].tolist()
                dst_block_id = block_ids[dst_col]
                for layer_name in kv_cache_group.layer_names:
                    mamba_type = _get_mamba_spec(kv_cache_group, layer_name).mamba_type
                    copy_funcs = copy_funcs_by_type[mamba_type]
                    states = forward_context[layer_name].kv_cache
                    if len(states) < len(copy_funcs):
                        raise ValueError(
                            f"Expected at least {len(copy_funcs)} Mamba state "
                            f"tensors, got {len(states)}"
                        )
                    for state, copy_func in zip(states, copy_funcs):
                        copy_spec = copy_func(state, block_ids, src_col, 1)
                        copy = (
                            state[dst_block_id].data_ptr(),
                            copy_spec.start_addr,
                            copy_spec.num_elements * state.element_size(),
                        )
                        if batch_copy is None:
                            ctypes.memmove(*copy)
                        elif copy[0] != copy[1] and copy[2] != 0:
                            pending.append(copy)
        if batch_copy is not None and pending and not batch_copy(pending):
            for copy in pending:
                ctypes.memmove(*copy)

    def get_model_specific_attn_metadata(
        self, input_batch: InputBatch
    ) -> ModelSpecificAttnMetadata | None:
        if not self.vllm_config.num_speculative_tokens:
            return None
        is_prefilling = input_batch.is_prefilling_np
        if is_prefilling is None:
            # Profiling has no scheduled requests or speculative rows.
            return None
        if input_batch.prefill_runs_as_decode_np is not None:
            is_prefilling = is_prefilling & ~input_batch.prefill_runs_as_decode_np
        drafts = input_batch.num_draft_tokens_per_req
        num_decode_draft_tokens = np.full(input_batch.num_reqs, -1, dtype=np.int32)
        if drafts is not None:
            np.copyto(num_decode_draft_tokens, drafts, where=drafts > 0)
        return MambaHybridAttnMetadata(
            num_decode_draft_tokens=torch.from_numpy(num_decode_draft_tokens),
            is_prefilling=torch.from_numpy(is_prefilling),
        )

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_rejected: torch.Tensor,
    ) -> None:
        # Both GDN verification paths leave the state after the committed
        # input in column one. Promote it to column zero on rejection.
        assert self._block_tables is not None
        rejected = idx_mapping.numpy()[num_rejected.numpy() > 0]
        if rejected.size:
            for group_id in self._mamba_group_ids:
                self._block_tables.swap_first_two_blocks(group_id, rejected)
