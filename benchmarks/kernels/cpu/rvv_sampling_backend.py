# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Shorten top-k/top-p filtering for the RVV CPU worker."""

from unittest.mock import patch

import torch
import torch.nn.functional as F


def small_top_k_top_p_cpu(logits, k, p, baseline):
    width = 64
    if (
        k is None
        or p is None
        or logits.dtype != torch.float32
        or logits.device.type != "cpu"
        or logits.ndim != 2
        or logits.size(0) == 0
        or logits.size(1) < 4096
        or not bool(((k >= 1) & (k <= width // 2)).all())
    ):
        return None

    candidates = logits.topk(width, dim=-1).values.flip((-1,))
    floor = candidates.gather(1, (width - k).unsqueeze(1).long())
    complete = (candidates[:, :1] < floor) & candidates[:, -1:].isfinite()
    suffix = candidates.masked_fill(candidates < floor, -torch.inf)

    # Drop whole vector groups of -inf. Padding preserves the FP32 lanes used
    # by ATen softmax and removes only leading zeros from its cumulative sum.
    padded = F.pad(suffix, (logits.size(1) % width, 0), value=-torch.inf)
    probabilities = padded.softmax(dim=-1)
    torch.cumsum(probabilities, dim=-1, out=probabilities)
    drop = probabilities[:, -width:] <= 1 - p.unsqueeze(1)
    drop[:, -1] = False
    first_kept = drop.sum(dim=1, keepdim=True)
    threshold = suffix.gather(1, first_kept)
    previous = suffix.gather(1, (first_kept - 1).clamp_min(0))
    split_tie = (first_kept != 0) & (previous == threshold)
    fallback_rows = (~(complete & ~split_tie).squeeze(1)).nonzero(as_tuple=True)[0]
    if fallback_rows.numel() == logits.size(0):
        return None

    minimum = threshold.maximum(floor)
    if fallback_rows.numel():
        # The reference sort decides which tied token IDs survive.
        fallback = baseline(
            logits.index_select(0, fallback_rows),
            k.index_select(0, fallback_rows),
            p.index_select(0, fallback_rows),
        )
        minimum.index_fill_(0, fallback_rows, -torch.inf)
    logits.masked_fill_(logits < minimum, -torch.inf)
    if fallback_rows.numel():
        logits.index_copy_(0, fallback_rows, fallback)
    return logits


def sampling_dispatch(calls: dict[str, int]):
    from vllm.v1.sample.ops import topk_topp_sampler

    baseline = topk_topp_sampler.apply_top_k_top_p_pytorch

    def dispatch(logits, k, p, allow_cpu_sync=False):
        if allow_cpu_sync:
            result = small_top_k_top_p_cpu(logits, k, p, baseline)
            if result is not None:
                key = "rvv_small_top_k_top_p"
                calls[key] = calls.get(key, 0) + 1
                return result
        return baseline(logits, k, p, allow_cpu_sync)

    return patch.object(topk_topp_sampler, "apply_top_k_top_p_pytorch", dispatch)
