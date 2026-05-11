import unittest

import torch

from qwen_slider_math import apply_qwen_slider_to_tensor, build_qwen_direction


class QwenSliderMathTest(unittest.TestCase):
    def test_mean_token_delta_broadcasts_to_base_tokens(self):
        base = torch.zeros(1, 4, 3)
        positive = torch.ones(1, 2, 3)
        negative = torch.zeros(1, 3, 3)

        guided = apply_qwen_slider_to_tensor(
            base,
            positive,
            negative,
            slider_weight=2.0,
            direction_mode="mean_token_delta",
            normalize_delta=False,
            delta_scale=1.0,
            clamp_delta_norm=0.0,
        )

        self.assertEqual(tuple(guided.shape), (1, 4, 3))
        self.assertTrue(torch.allclose(guided, torch.full((1, 4, 3), 2.0)))

    def test_normalized_mean_direction_has_unit_norm(self):
        base = torch.zeros(1, 5, 2)
        positive = torch.tensor([[[3.0, 4.0]]])
        negative = torch.zeros(1, 1, 2)

        direction = build_qwen_direction(
            base,
            positive,
            negative,
            direction_mode="mean_token_delta",
            normalize_delta=True,
            delta_scale=1.0,
            clamp_delta_norm=0.0,
        )

        self.assertEqual(tuple(direction.shape), (1, 1, 2))
        self.assertTrue(torch.allclose(direction.flatten(1).norm(dim=1), torch.tensor([1.0])))

    def test_aligned_sequence_delta_pads_to_base_length(self):
        base = torch.zeros(1, 3, 2)
        positive = torch.ones(1, 1, 2)
        negative = torch.zeros(1, 1, 2)

        guided = apply_qwen_slider_to_tensor(
            base,
            positive,
            negative,
            slider_weight=1.0,
            direction_mode="aligned_sequence_delta",
            normalize_delta=False,
            delta_scale=1.0,
            clamp_delta_norm=0.0,
        )

        expected = torch.tensor([[[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]]])
        self.assertTrue(torch.equal(guided, expected))

    def test_clamp_limits_global_norm(self):
        base = torch.zeros(1, 1, 2)
        positive = torch.tensor([[[6.0, 8.0]]])
        negative = torch.zeros(1, 1, 2)

        direction = build_qwen_direction(
            base,
            positive,
            negative,
            direction_mode="mean_token_delta",
            normalize_delta=False,
            delta_scale=1.0,
            clamp_delta_norm=2.0,
        )

        self.assertTrue(torch.allclose(direction.flatten(1).norm(dim=1), torch.tensor([2.0])))

    def test_zero_delta_does_not_create_nan(self):
        base = torch.zeros(1, 2, 2)
        positive = torch.ones(1, 1, 2)
        negative = torch.ones(1, 1, 2)

        guided = apply_qwen_slider_to_tensor(
            base,
            positive,
            negative,
            slider_weight=5.0,
            direction_mode="mean_token_delta",
            normalize_delta=True,
            delta_scale=1.0,
            clamp_delta_norm=0.0,
        )

        self.assertFalse(torch.isnan(guided).any())
        self.assertTrue(torch.equal(guided, base))

    def test_hidden_dim_mismatch_raises(self):
        base = torch.zeros(1, 2, 3)
        positive = torch.zeros(1, 2, 4)
        negative = torch.zeros(1, 2, 3)

        with self.assertRaisesRegex(RuntimeError, "hidden dim mismatch"):
            build_qwen_direction(base, positive, negative)


if __name__ == "__main__":
    unittest.main()

