import unittest

from preset_loader import get_categories, get_preset, get_slider_names, load_presets


class PresetLoaderTest(unittest.TestCase):
    def test_loads_expected_categories(self):
        self.assertEqual(get_categories(), ["face", "expression", "effect", "style", "relation"])

    def test_loads_at_least_ten_presets(self):
        total = sum(len(entries) for entries in load_presets().values())
        self.assertGreaterEqual(total, 10)

    def test_slider_names_are_qualified(self):
        names = get_slider_names()
        self.assertIn("face:mature_face", names)
        self.assertIn("effect:smoke_density", names)
        self.assertIn("relation:relation_closeness", names)

    def test_get_preset_by_category_and_name(self):
        preset = get_preset("face", "mature_face")
        self.assertEqual(preset["name"], "mature_face")
        self.assertIn("mature adult", preset["positive"])
        self.assertIn("young", preset["negative"])

    def test_get_preset_by_qualified_name(self):
        preset = get_preset("face", "effect:smoke_density")
        self.assertEqual(preset["category"], "effect")
        self.assertEqual(preset["name"], "smoke_density")

    def test_unknown_preset_raises(self):
        with self.assertRaisesRegex(RuntimeError, "not found"):
            get_preset("face", "missing")


if __name__ == "__main__":
    unittest.main()
