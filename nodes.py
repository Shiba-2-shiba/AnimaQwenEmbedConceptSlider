from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

from .conditioning_utils import apply_qwen_slider_to_conditioning
from .preset_loader import get_categories, get_preset, get_slider_names
from .qwen_slider_math import DIRECTION_MODES, TOKEN_TARGET_MODES


class AnimaQwenEmbedConceptSlider(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AnimaQwenEmbedConceptSlider",
            display_name="Anima Qwen Embed Concept Slider",
            category="advanced/conditioning/anima",
            description=(
                "Inference-time concept slider for Anima/Qwen hidden-state CONDITIONING. "
                "Applies base + slider_weight * (Qwen positive concept - Qwen negative concept)."
            ),
            inputs=[
                io.Conditioning.Input("base_conditioning"),
                io.Conditioning.Input("positive_concept_conditioning"),
                io.Conditioning.Input("negative_concept_conditioning"),
                io.Float.Input("slider_weight", default=0.0, min=-8.0, max=8.0, step=0.01),
                io.Combo.Input("direction_mode", options=DIRECTION_MODES, default="mean_token_delta"),
                io.Boolean.Input("normalize_delta", default=True),
                io.Float.Input("delta_scale", default=1.0, min=0.0, max=20.0, step=0.01),
                io.Float.Input("clamp_delta_norm", default=0.0, min=0.0, max=1000.0, step=0.01),
                io.Boolean.Input(
                    "debug_log",
                    default=False,
                    advanced=True,
                    tooltip="Print tensor shape, dtype, device, and norm diagnostics to the ComfyUI console.",
                ),
            ],
            outputs=[
                io.Conditioning.Output(display_name="guided_conditioning"),
            ],
        )

    @classmethod
    def execute(
        cls,
        base_conditioning,
        positive_concept_conditioning,
        negative_concept_conditioning,
        slider_weight,
        direction_mode,
        normalize_delta,
        delta_scale,
        clamp_delta_norm,
        debug_log,
    ) -> io.NodeOutput:
        guided = apply_qwen_slider_to_conditioning(
            base_conditioning,
            positive_concept_conditioning,
            negative_concept_conditioning,
            slider_weight=slider_weight,
            direction_mode=direction_mode,
            normalize_delta=normalize_delta,
            delta_scale=delta_scale,
            clamp_delta_norm=clamp_delta_norm,
            debug_log=debug_log,
        )
        return io.NodeOutput(guided)


class AnimaQwenTargetedEmbedConceptSlider(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AnimaQwenTargetedEmbedConceptSlider",
            display_name="Anima Qwen Targeted Embed Concept Slider",
            category="advanced/conditioning/anima",
            description=(
                "Token-targeted concept slider for Anima/Qwen hidden-state CONDITIONING. "
                "Applies concept direction only to the selected token range while preserving "
                "the legacy slider node."
            ),
            inputs=[
                io.Conditioning.Input("base_conditioning"),
                io.Conditioning.Input("positive_concept_conditioning"),
                io.Conditioning.Input("negative_concept_conditioning"),
                io.Float.Input("slider_weight", default=0.0, min=-8.0, max=8.0, step=0.01),
                io.Combo.Input("direction_mode", options=DIRECTION_MODES, default="mean_token_delta"),
                io.Boolean.Input("normalize_delta", default=True),
                io.Float.Input("delta_scale", default=1.0, min=0.0, max=20.0, step=0.01),
                io.Float.Input("clamp_delta_norm", default=0.0, min=0.0, max=1000.0, step=0.01),
                io.Combo.Input("target_mode", options=TOKEN_TARGET_MODES, default="all"),
                io.Float.Input("target_ratio", default=0.35, min=0.0, max=1.0, step=0.01),
                io.Float.Input("target_start_ratio", default=0.0, min=0.0, max=1.0, step=0.01),
                io.Float.Input("target_end_ratio", default=0.35, min=0.0, max=1.0, step=0.01),
                io.Float.Input("mask_floor", default=0.0, min=0.0, max=1.0, step=0.01),
                io.Boolean.Input(
                    "debug_log",
                    default=False,
                    advanced=True,
                    tooltip="Print tensor, token mask, and effective delta diagnostics to the ComfyUI console.",
                ),
            ],
            outputs=[
                io.Conditioning.Output(display_name="guided_conditioning"),
            ],
        )

    @classmethod
    def execute(
        cls,
        base_conditioning,
        positive_concept_conditioning,
        negative_concept_conditioning,
        slider_weight,
        direction_mode,
        normalize_delta,
        delta_scale,
        clamp_delta_norm,
        target_mode,
        target_ratio,
        target_start_ratio,
        target_end_ratio,
        mask_floor,
        debug_log,
    ) -> io.NodeOutput:
        guided = apply_qwen_slider_to_conditioning(
            base_conditioning,
            positive_concept_conditioning,
            negative_concept_conditioning,
            slider_weight=slider_weight,
            direction_mode=direction_mode,
            normalize_delta=normalize_delta,
            delta_scale=delta_scale,
            clamp_delta_norm=clamp_delta_norm,
            target_mode=target_mode,
            target_ratio=target_ratio,
            target_start_ratio=target_start_ratio,
            target_end_ratio=target_end_ratio,
            mask_floor=mask_floor,
            debug_log=debug_log,
        )
        return io.NodeOutput(guided)


class AnimaQwenSliderPresetLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AnimaQwenSliderPresetLoader",
            display_name="Anima Qwen Slider Preset Loader",
            category="advanced/conditioning/anima",
            description=(
                "Loads bundled concept prompt pairs for Anima Qwen Embed Concept Slider. "
                "Use these prompts only for the slider concept branch, separate from the base prompt."
            ),
            inputs=[
                io.Combo.Input("preset_category", options=get_categories(), default="face"),
                io.Combo.Input("slider_name", options=get_slider_names(), default="face:mature_face"),
            ],
            outputs=[
                io.String.Output(display_name="slider_name"),
                io.String.Output(display_name="positive_concept_prompt"),
                io.String.Output(display_name="negative_concept_prompt"),
                io.Float.Output(display_name="default_weight"),
                io.Float.Output(display_name="min_weight"),
                io.Float.Output(display_name="max_weight"),
                io.String.Output(display_name="notes"),
            ],
        )

    @classmethod
    def execute(cls, preset_category, slider_name) -> io.NodeOutput:
        preset = get_preset(preset_category, slider_name)
        qualified_name = f"{preset['category']}:{preset['name']}"
        return io.NodeOutput(
            qualified_name,
            preset["positive"],
            preset["negative"],
            preset["default_weight"],
            preset["min_weight"],
            preset["max_weight"],
            preset["notes"],
        )


class AnimaQwenEmbedConceptSliderExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            AnimaQwenEmbedConceptSlider,
            AnimaQwenTargetedEmbedConceptSlider,
            AnimaQwenSliderPresetLoader,
        ]


async def comfy_entrypoint() -> AnimaQwenEmbedConceptSliderExtension:
    return AnimaQwenEmbedConceptSliderExtension()
