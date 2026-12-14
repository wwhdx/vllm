# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vllm.utils.rvv_defaults import RVVDefaults, pacc_enabled, rvv_enabled


class TestRVVDefaults(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.library = Mock()

    def resolve(self, *, optimized=True, fp32_state=True, aligned=True):
        return RVVDefaults.resolve(
            self.library, optimized=optimized, fp32_state=fp32_state, aligned=aligned
        )

    def test_bundled_and_custom(self):
        self.assertTrue(all(vars(self.resolve()).values()))
        self.assertFalse(any(vars(self.resolve(optimized=False)).values()))
        os.environ["RVV_LM_HEAD_GREEDY"] = "1"
        self.assertTrue(self.resolve(optimized=False).greedy)

    @patch("pathlib.Path.is_char_device")
    def test_pacc_default(self, device):
        device.return_value = True
        self.library.is_file.return_value = True
        self.assertTrue(pacc_enabled(self.library, optimized=True))
        self.assertFalse(pacc_enabled(self.library, optimized=False))
        device.side_effect = [True, True, True, False]
        self.assertFalse(pacc_enabled(self.library, optimized=True))
        self.library.is_file.return_value = False
        self.assertFalse(pacc_enabled(self.library, optimized=True))
        os.environ["RVV_PACC"] = "1"
        self.assertTrue(pacc_enabled(self.library, optimized=False))
        os.environ["RVV_PACC"] = "0"
        self.assertFalse(pacc_enabled(self.library, optimized=True))
        os.environ["RVV_PACC"] = "yes"
        with self.assertRaisesRegex(ValueError, "RVV_PACC"):
            pacc_enabled(self.library, optimized=True)

    def test_previous_server_profile(self):
        defaults = self.resolve()
        flags = (
            "RVV_DECODER_LAYER",
            "RVV_PACKED_GATE_CODEC",
            "RVV_PACKED_DOWN_CODEC",
            "RVV_GDN_BLOCKED_STATE",
            "RVV_GDN_PREFILL_CHECKPOINT",
            "RVV_GDN_PROJECTION_CODEC",
            "RVV_ATTN_PROJECTION_CODEC",
            "RVV_LM_HEAD_CODEC",
            "RVV_LM_HEAD_GREEDY",
            "RVV_MMAP_EXPERTS",
        )
        os.environ.update(dict.fromkeys(flags, "1"))
        self.assertEqual(self.resolve(optimized=False), defaults)
        os.environ.update(dict.fromkeys(flags, "0"))
        self.assertFalse(any(vars(self.resolve()).values()))

    def test_decoder_dependency(self):
        os.environ["RVV_DECODER_LAYER"] = "0"
        options = self.resolve()
        self.assertFalse(options.gdn_projection or options.attn_projection)
        self.assertTrue(options.greedy)
        os.environ["RVV_ATTN_PROJECTION_CODEC"] = "1"
        with self.assertRaisesRegex(ValueError, "RVV_ATTN_PROJECTION_CODEC"):
            self.resolve()

    def test_checkpoint_dependency(self):
        self.assertFalse(self.resolve(fp32_state=False).blocked)
        self.assertFalse(self.resolve(aligned=False).checkpoints)
        os.environ["RVV_GDN_BLOCKED_STATE"] = "0"
        self.assertFalse(self.resolve().checkpoints)
        os.environ["RVV_GDN_PREFILL_CHECKPOINT"] = "1"
        with self.assertRaisesRegex(ValueError, "RVV_GDN_PREFILL_CHECKPOINT"):
            self.resolve()

    def test_missing_symbol(self):
        del self.library.rvv_full_attention_input_codec_bf16
        self.assertFalse(self.resolve().attn_projection)
        self.assertTrue(self.resolve().gdn_projection)
        os.environ["RVV_ATTN_PROJECTION_CODEC"] = "1"
        with self.assertRaisesRegex(ValueError, "rvv_full_attention_input_codec"):
            self.resolve()

    def test_legacy_library(self):
        self.library = SimpleNamespace()
        self.assertEqual([k for k, v in vars(self.resolve()).items() if v], ["mmap"])

    def test_override(self):
        os.environ["RVV_LM_HEAD_GREEDY"] = "0"
        self.assertFalse(self.resolve().greedy)
        self.assertTrue(self.resolve().lm_codec)
        os.environ["RVV_HYBRID_CACHE_PROBE"] = "false"
        with self.assertRaisesRegex(ValueError, "RVV_HYBRID_CACHE_PROBE"):
            rvv_enabled("RVV_HYBRID_CACHE_PROBE", True)
