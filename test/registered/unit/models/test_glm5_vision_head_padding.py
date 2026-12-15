"""Checkpoint QKV layout must follow the encoder's TP, not language TP."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention import vision_utils
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestVisionHeadPadding(unittest.TestCase):
    def config(self, heads):
        return SimpleNamespace(
            vision_config=SimpleNamespace(num_heads=heads, hidden_size=heads * 4)
        )

    def update(self, config, tp, dp=False):
        with mock.patch.object(
            vision_utils, "get_parallel", return_value=SimpleNamespace(attn_tp_size=tp)
        ):
            vision_utils.update_vit_attn_dummy_heads_config(
                config, use_data_parallel=dp
            )

    def test_replicated_encoder_preserves_checkpoint_qkv(self):
        for heads, tp in [(16, 32), (2, 4)]:
            with self.subTest(heads=heads, tp=tp):
                config = self.config(heads)
                self.update(config, tp, dp=True)
                self.assertEqual(config.vision_config.head_dim, 4)
                self.assertEqual(config.vision_config.num_dummy_heads, 0)
                for suffix, shape in [
                    ("weight", (3 * heads * 4, 8)),
                    ("bias", (3 * heads * 4,)),
                ]:
                    weight = torch.arange(torch.tensor(shape).prod().item()).reshape(
                        shape
                    )
                    loaded = vision_utils.pad_vit_attn_dummy_heads(
                        config, f"visual.blocks.0.attn.qkv_proj.{suffix}", weight
                    )
                    self.assertIs(loaded, weight)

    def test_tensor_parallel_padding_preserves_qkv_boundaries(self):
        config = self.config(2)
        self.update(config, 4)
        self.assertEqual(config.vision_config.num_dummy_heads, 2)
        for suffix, shape in [("weight", (24, 8)), ("bias", (24,))]:
            weight = torch.arange(torch.tensor(shape).prod().item()).reshape(shape)
            padded = vision_utils.pad_vit_attn_dummy_heads(
                config, f"visual.blocks.0.attn.qkv_proj.{suffix}", weight
            )
            for actual, original in zip(padded.chunk(3), weight.chunk(3)):
                torch.testing.assert_close(actual[:8], original)
                self.assertEqual(torch.count_nonzero(actual[8:]).item(), 0)

    def test_attention_tp_can_divide_heads_without_dp_encoder(self):
        config = self.config(16)
        self.update(config, 8)
        self.assertEqual(config.vision_config.num_dummy_heads, 0)

    def test_replicated_encoder_clears_previous_padding(self):
        config = self.config(16)
        self.update(config, 32)
        self.assertEqual(config.vision_config.num_dummy_heads, 16)
        self.update(config, 32, dp=True)
        self.assertEqual(config.vision_config.num_dummy_heads, 0)


if __name__ == "__main__":
    unittest.main()
