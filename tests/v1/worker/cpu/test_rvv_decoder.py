# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Verify decode buffer lifetimes and statistics for partially fused groups."""

import ctypes

import pytest
import torch

from vllm.v1.worker.cpu.rvv.rvv_decoder_backend import (
    _codec_prefixes,
    _decode_outputs,
    _ProjectionCodec,
)


@pytest.mark.parametrize("batch", [1, 4, 8])
@torch.inference_mode()
def test_private_decode_pairs_never_alias_inputs_or_exposed_results(batch):
    hidden = torch.zeros(batch, 2048, dtype=torch.bfloat16)
    pairs = [None, None]
    first = _decode_outputs(hidden, pairs)
    second = _decode_outputs(first[0], pairs)
    assert len({t.data_ptr() for t in (hidden, *first, *second)}) == 5
    assert _decode_outputs(second[0], pairs) is first
    assert _decode_outputs(first[0], pairs) is second

    # An eager fallback or hook may retain either input. Stop recycling both
    # pairs for this forward, even if later blocks can run natively again.
    pairs.clear()
    escaped = [*first, *second]
    for i, tensor in enumerate(escaped, 1):
        tensor.fill_(i)
    later = [_decode_outputs(hidden, pairs) for _ in range(3)]
    later.append(_decode_outputs(hidden, [None, None]))
    for out, residual in later:
        out.fill_(10)
        residual.fill_(11)
    assert len({t.data_ptr() for pair in later for t in pair}) == 8
    assert not hidden.count_nonzero()
    for i, tensor in enumerate(escaped, 1):
        assert torch.equal(tensor, torch.full_like(tensor, i))


@pytest.mark.parametrize("projected", [False, True])
@pytest.mark.parametrize("experts", [False, True])
def test_decode_codec_counts_match_completed_prefixes(projected, experts):
    table = (_ProjectionCodec * 4)()
    space = ctypes.addressof(table)
    table[1].qkvz.headers = space
    table[2].out.headers = space
    table[3].qkvz.headers = table[3].out.headers = space
    encoded = (ctypes.c_void_p * 4)(space, None, space, None)
    counts = _codec_prefixes(
        4, encoded if experts else None, table if projected else None
    )
    # A partial chain can finish at any index, including before layer zero.
    for done in range(5):
        expected = (
            sum(bool(p.qkvz.headers or p.out.headers) for p in table[:done]),
            sum(pointer is not None for pointer in encoded[:done]),
        )
        assert counts[done] == (
            expected[0] if projected else 0,
            expected[1] if experts else 0,
        )
