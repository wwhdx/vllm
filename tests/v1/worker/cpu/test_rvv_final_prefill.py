# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Only a live final-prefill binding may delegate to its owning decoder."""

from copy import copy
from functools import wraps

import pytest
import torch

from vllm.v1.worker.cpu.rvv.rvv_decoder_backend import (
    _delegates_decode,
    patch_final_prefill,
)


def test_final_prefill_binding_is_scoped_to_layer_and_decoder():
    layer = torch.nn.ReLU()
    baseline = layer.forward
    x = torch.tensor([-3, 4])
    expected = baseline(x)

    def prefill(value):
        return baseline(value)

    with patch_final_prefill(layer, prefill):
        assert _delegates_decode(layer, torch.nn.ReLU.forward)
        assert not _delegates_decode(layer, torch.nn.Identity.forward)
        assert not _delegates_decode(copy(layer), torch.nn.ReLU.forward)
        assert torch.equal(layer(x), expected)

        # A second wrapper may have semantics of its own, even if it retains
        # the first wrapper's metadata and the same decoder class.
        @wraps(prefill)
        def another(value):
            return prefill(value) + 1

        with patch_final_prefill(layer, another):
            assert not _delegates_decode(layer, torch.nn.ReLU.forward)
            assert torch.equal(layer(x), expected + 1)
        assert _delegates_decode(layer, torch.nn.ReLU.forward)

    assert not _delegates_decode(layer, torch.nn.ReLU.forward)
    assert layer.forward == baseline
    assert torch.equal(layer(x), expected)


def test_user_overrides_before_and_after_final_prefill():
    layer = torch.nn.Identity()
    x = torch.tensor([3])
    original = layer.forward

    def custom(value):
        return original(value) * 2

    with patch_final_prefill(layer, original):
        assert _delegates_decode(layer, torch.nn.Identity.forward)
        layer.forward = custom
        assert not _delegates_decode(layer, torch.nn.Identity.forward)
        assert torch.equal(layer(x), 2 * x)

    layer.forward = custom
    with (
        pytest.raises(RuntimeError, match="teardown"),
        patch_final_prefill(layer, lambda value: custom(value) + 1),
    ):
        assert not _delegates_decode(layer, torch.nn.Identity.forward)
        assert torch.equal(layer(x), 2 * x + 1)
        raise RuntimeError("teardown")

    assert layer.forward is custom
    assert torch.equal(layer(x), 2 * x)
