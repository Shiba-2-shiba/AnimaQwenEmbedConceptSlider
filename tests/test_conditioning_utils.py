import unittest

import torch

from conditioning_utils import apply_qwen_slider_to_conditioning


class ConditioningUtilsTest(unittest.TestCase):
    def test_applies_slider_and_preserves_metadata_copy(self):
        base = [[torch.zeros(1, 2, 2), {"foo": "bar"}]]
        positive = [[torch.ones(1, 1, 2), {}]]
        negative = [[torch.zeros(1, 1, 2), {}]]

        guided = apply_qwen_slider_to_conditioning(
            base,
            positive,
            negative,
            slider_weight=1.0,
            direction_mode="mean_token_delta",
            normalize_delta=False,
            delta_scale=1.0,
            clamp_delta_norm=0.0,
        )

        self.assertEqual(guided[0][1], {"foo": "bar"})
        self.assertIsNot(guided[0][1], base[0][1])
        self.assertTrue(torch.equal(guided[0][0], torch.ones(1, 2, 2)))

    def test_debug_log_reports_tensor_diagnostics_without_changing_output(self):
        base = [[torch.zeros(1, 2, 2), {"foo": "bar"}]]
        positive = [[torch.ones(1, 1, 2), {}]]
        negative = [[torch.zeros(1, 1, 2), {}]]

        with self.assertLogs("conditioning_utils", level="INFO") as logs:
            guided = apply_qwen_slider_to_conditioning(
                base,
                positive,
                negative,
                slider_weight=1.0,
                direction_mode="mean_token_delta",
                normalize_delta=False,
                delta_scale=1.0,
                clamp_delta_norm=0.0,
                debug_log=True,
            )

        joined_logs = "\n".join(logs.output)
        self.assertIn("AnimaQwenEmbedConceptSlider", joined_logs)
        self.assertIn("slider_weight=1.0", joined_logs)
        self.assertIn("metadata_keys=['foo']", joined_logs)
        self.assertTrue(torch.equal(guided[0][0], torch.ones(1, 2, 2)))


if __name__ == "__main__":
    unittest.main()
