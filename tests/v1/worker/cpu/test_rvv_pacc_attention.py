# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import vllm
from vllm import _cpu_ops as ops
from vllm.v1.attention.backends.cpu_attn import CPUAttentionMetadata
from vllm.v1.worker.cpu.rvv.rvv_pacc_attention import PACCAttentionBackend


class TestPrefillSplit(unittest.TestCase):
    def setUp(self):
        # The RVV scheduler op is unavailable on non-RISC-V test hosts.
        self.enterContext(
            patch.object(
                ops, "cpu_attn_get_scheduler_metadata", return_value=torch.ones(1)
            )
        )

    def backend(self, prefix=None, tiled=True, supports_prefill=lambda _: True):
        library = SimpleNamespace(rvv_pacc_attention_cpu_prefix=prefix)
        return PACCAttentionBackend(
            SimpleNamespace(library=library), Mock(), Mock(), supports_prefill, tiled
        )

    @staticmethod
    def metadata(lengths=(31104,), offsets=(0, 3456)):
        return CPUAttentionMetadata(
            query_start_loc=torch.tensor(offsets),
            seq_lens=torch.tensor(lengths),
            num_actual_tokens=offsets[-1],
            max_query_len=offsets[1],
            max_seq_len=max(lengths),
            block_table=torch.zeros((len(lengths), 114), dtype=torch.int32),
            slot_mapping=torch.arange(offsets[-1]),
            scheduler_metadata=torch.ones(1),
        )

    def test_tuned_single_request(self):
        for q, kv, cut in ((3456, 31104, 384), (3200, 131072, 384)):
            with self.subTest(q=q, kv=kv):
                prefix = Mock(return_value=cut)
                backend = self.backend(prefix)
                plan = backend._plan(self.metadata((kv,), (0, q)))
                self.assertEqual(plan.queries, slice(cut, q))
                self.assertEqual(plan.cpu_spans[0].queries, slice(0, cut))
                self.assertEqual(plan.cpu_spans[0].seq_lens.tolist(), [kv - q + cut])
                prefix.assert_called_once_with(q, kv)

    def test_bundled_prefix(self):
        path = Path(vllm.__file__).parent / "rvv_qwen36_pacc.so"
        if not path.exists():
            self.skipTest("Requires a wheel with the RVV PACC backend")
        prefix = ctypes.CDLL(str(path)).rvv_pacc_attention_cpu_prefix
        prefix.argtypes = [ctypes.c_int, ctypes.c_int]
        prefix.restype = ctypes.c_int
        for q, kv, cut in (
            (3456, 6912, 0),
            (3456, 8192, 384),
            (3456, 127872, 384),
            (3200, 131072, 384),
            (3200, 16384, 0),
            (1664, 32768, 0),
        ):
            with self.subTest(q=q, kv=kv):
                self.assertEqual(prefix(q, kv), cut)

    def test_legacy_or_invalid_hint(self):
        metadata = self.metadata()
        legacy = self.backend()._plan(metadata).queries
        self.assertNotEqual(legacy.start, 832)
        for value in (0, -32, 833, 3456, 3488):
            backend = self.backend(Mock(return_value=value))
            self.assertEqual(backend._plan(metadata).queries, legacy)
        # Accept the request, reject its hinted split, then accept the fallback.
        backend = self.backend(
            Mock(return_value=832),
            supports_prefill=Mock(side_effect=[True, False, True]),
        )
        self.assertEqual(backend._plan(metadata).queries, legacy)

    def test_ordinary_or_mixed_batch(self):
        prefix = Mock(return_value=832)
        self.backend(prefix, tiled=False)._plan(self.metadata())
        self.backend(prefix)._plan(self.metadata((31104, 1024), (0, 3456, 3457)))
        self.backend(prefix)._plan(self.metadata((31105,)))
        prefix.assert_not_called()


if __name__ == "__main__":
    unittest.main()
