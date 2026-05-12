import json
import os


PRESET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "presets")
PRESET_FILES = {
    "face": "face_sliders.json",
    "expression": "expression_sliders.json",
    "effect": "effect_sliders.json",
    "style": "style_sliders.json",
    "relation": "relation_sliders.json",
}
REQUIRED_FIELDS = {
    "name",
    "display_name",
    "category",
    "positive",
    "negative",
    "default_weight",
    "min_weight",
    "max_weight",
    "notes",
}

_CACHE = None


def _read_json_file(path):
    with open(path, "r", encoding="utf-8") as preset_file:
        data = json.load(preset_file)
    if not isinstance(data, list):
        raise RuntimeError(f"Preset file must contain a list: {path}")
    return data


def _validate_preset(preset, path):
    if not isinstance(preset, dict):
        raise RuntimeError(f"Preset entry must be an object in {path}.")

    missing = sorted(REQUIRED_FIELDS.difference(preset))
    if missing:
        raise RuntimeError(
            f"Preset '{preset.get('name', '<unnamed>')}' in {path} is missing: {', '.join(missing)}."
        )

    for key in ("name", "display_name", "category", "positive", "negative", "notes"):
        if not isinstance(preset[key], str) or not preset[key].strip():
            raise RuntimeError(f"Preset field '{key}' must be a non-empty string in {path}.")

    for key in ("default_weight", "min_weight", "max_weight"):
        try:
            preset[key] = float(preset[key])
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"Preset field '{key}' must be numeric in {path}.") from exc

    if preset["min_weight"] > preset["max_weight"]:
        raise RuntimeError(f"Preset '{preset['name']}' has min_weight > max_weight.")

    return dict(preset)


def load_presets():
    global _CACHE
    if _CACHE is not None:
        return _CACHE

    presets = {}
    for category, filename in PRESET_FILES.items():
        path = os.path.join(PRESET_DIR, filename)
        entries = []
        seen_names = set()
        for raw_preset in _read_json_file(path):
            preset = _validate_preset(raw_preset, path)
            if preset["category"] != category:
                raise RuntimeError(
                    f"Preset '{preset['name']}' category mismatch: {preset['category']} != {category}."
                )
            if preset["name"] in seen_names:
                raise RuntimeError(f"Duplicate preset name '{preset['name']}' in category '{category}'.")
            seen_names.add(preset["name"])
            entries.append(preset)
        presets[category] = entries

    _CACHE = presets
    return presets


def get_categories():
    return list(PRESET_FILES.keys())


def get_slider_names():
    names = []
    for category, entries in load_presets().items():
        names.extend(f"{category}:{preset['name']}" for preset in entries)
    return names


def get_preset(category, slider_name):
    presets = load_presets()
    if category not in presets:
        raise RuntimeError(f"Unknown preset category: {category}")

    selected_category = category
    selected_name = slider_name
    if ":" in slider_name:
        selected_category, selected_name = slider_name.split(":", 1)
        if selected_category not in presets:
            raise RuntimeError(f"Unknown preset category in slider_name: {selected_category}")

    for preset in presets[selected_category]:
        if preset["name"] == selected_name:
            return dict(preset)

    raise RuntimeError(
        f"Slider preset not found: category={selected_category}, slider_name={selected_name}"
    )
