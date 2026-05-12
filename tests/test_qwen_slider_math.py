import unittest

import torch

from qwen_slider_math import apply_qwen_slider_to_tensor, build_qwen_direction, build_token_mask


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

    def test_all_token_mask_is_all_ones(self):
        base = torch.zeros(2, 5, 3)

        mask = build_token_mask(base, target_mode="all")

        self.assertEqual(tuple(mask.shape), (2, 5, 1))
        self.assertTrue(torch.equal(mask, torch.ones(2, 5, 1)))

    def test_prefix_token_mask_targets_leading_tokens(self):
        base = torch.zeros(1, 5, 2)

        mask = build_token_mask(base, target_mode="prefix", target_ratio=0.5)

        expected = torch.tensor([[[1.0], [1.0], [1.0], [0.0], [0.0]]])
        self.assertTrue(torch.equal(mask, expected))

    def test_suffix_token_mask_targets_trailing_tokens(self):
        base = torch.zeros(1, 5, 2)

        mask = build_token_mask(base, target_mode="suffix", target_ratio=0.5)

        expected = torch.tensor([[[0.0], [0.0], [1.0], [1.0], [1.0]]])
        self.assertTrue(torch.equal(mask, expected))

    def test_center_token_mask_targets_middle_tokens(self):
        base = torch.zeros(1, 5, 2)

        mask = build_token_mask(base, target_mode="center", target_ratio=0.5)

        expected = torch.tensor([[[0.0], [1.0], [1.0], [1.0], [0.0]]])
        self.assertTrue(torch.equal(mask, expected))

    def test_range_token_mask_accepts_reversed_ratios(self):
        base = torch.zeros(1, 5, 2)

        mask = build_token_mask(
            base,
            target_mode="range",
            target_start_ratio=0.75,
            target_end_ratio=0.25,
        )

        expected = torch.tensor([[[0.0], [1.0], [1.0], [1.0], [0.0]]])
        self.assertTrue(torch.equal(mask, expected))

    def test_soft_prefix_decay_is_monotonic(self):
        base = torch.zeros(1, 6, 2)

        mask = build_token_mask(base, target_mode="soft_prefix_decay", target_ratio=0.35)
        values = mask[0, :, 0]

        self.assertTrue(torch.all(values[:-1] >= values[1:]))
        self.assertTrue(torch.isclose(values[0], torch.tensor(1.0)))

    def test_mask_floor_keeps_out_of_range_delta(self):
        base = torch.zeros(1, 5, 2)

        mask = build_token_mask(base, target_mode="prefix", target_ratio=0.25, mask_floor=0.2)

        expected = torch.tensor([[[1.0], [1.0], [0.2], [0.2], [0.2]]])
        self.assertTrue(torch.allclose(mask, expected))

    def test_token_mask_preserves_dtype_and_device(self):
        base = torch.zeros(1, 5, 2, dtype=torch.float16)

        mask = build_token_mask(base, target_mode="range", target_start_ratio=0.25, target_end_ratio=0.75)

        self.assertEqual(mask.dtype, base.dtype)
        self.assertEqual(mask.device, base.device)

    def test_default_target_config_matches_existing_output(self):
        base = torch.zeros(1, 4, 3)
        positive = torch.ones(1, 2, 3)
        negative = torch.zeros(1, 3, 3)

        existing = apply_qwen_slider_to_tensor(
            base,
            positive,
            negative,
            slider_weight=2.0,
            direction_mode="mean_token_delta",
            normalize_delta=False,
            delta_scale=1.0,
            clamp_delta_norm=0.0,
        )
        targeted_default = apply_qwen_slider_to_tensor(
            base,
            positive,
            negative,
            slider_weight=2.0,
            direction_mode="mean_token_delta",
            normalize_delta=False,
            delta_scale=1.0,
            clamp_delta_norm=0.0,
            target_mode="all",
        )

        self.assertTrue(torch.equal(existing, targeted_default))

    def test_mean_token_delta_mask_broadcasts_over_direction(self):
        base = torch.zeros(1, 5, 2)
        positive = torch.ones(1, 1, 2)
        negative = torch.zeros(1, 1, 2)

        guided = apply_qwen_slider_to_tensor(
            base,
            positive,
            negative,
            slider_weight=2.0,
            direction_mode="mean_token_delta",
            normalize_delta=False,
            delta_scale=1.0,
            clamp_delta_norm=0.0,
            target_mode="prefix",
            target_ratio=0.25,
        )

        expected = torch.tensor([[[2.0, 2.0], [2.0, 2.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]])
        self.assertTrue(torch.equal(guided, expected))

    def test_aligned_sequence_delta_mask_applies_per_token(self):
        base = torch.zeros(1, 5, 2)
        positive = torch.ones(1, 5, 2)
        negative = torch.zeros(1, 5, 2)

        guided = apply_qwen_slider_to_tensor(
            base,
            positive,
            negative,
            slider_weight=1.0,
            direction_mode="aligned_sequence_delta",
            normalize_delta=False,
            delta_scale=1.0,
            clamp_delta_norm=0.0,
            target_mode="range",
            target_start_ratio=0.25,
            target_end_ratio=0.75,
        )

        expected = torch.tensor([[[0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [0.0, 0.0]]])
        self.assertTrue(torch.equal(guided, expected))


if __name__ == "__main__":
    unittest.main()
