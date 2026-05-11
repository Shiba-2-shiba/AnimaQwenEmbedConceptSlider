import logging

try:
    from .qwen_slider_math import apply_qwen_slider_to_tensor, ensure_rank3
except ImportError:
    from qwen_slider_math import apply_qwen_slider_to_tensor, ensure_rank3


LOGGER = logging.getLogger(__name__)


def _tensor_debug_summary(tensor):
    detached = tensor.detach()
    flat = detached.float().flatten(start_dim=1)
    norm = flat.norm(dim=1).cpu().tolist()
    max_abs = flat.abs().max(dim=1).values.cpu().tolist()
    return {
        "shape": tuple(detached.shape),
        "dtype": str(detached.dtype),
        "device": str(detached.device),
        "norm": [round(value, 6) for value in norm],
        "max_abs": [round(value, 6) for value in max_abs],
    }


def _effective_delta_for_base(delta, base_hidden, slider_weight):
    applied = float(slider_weight) * delta
    if applied.shape[1] == 1 and base_hidden.shape[1] != 1:
        return applied.expand(base_hidden.shape[0], base_hidden.shape[1], base_hidden.shape[2])
    return applied


def _delta_to_base_ratio(delta, base_hidden):
    delta_norm = delta.detach().float().flatten(start_dim=1).norm(dim=1)
    base_norm = base_hidden.detach().float().flatten(start_dim=1).norm(dim=1).clamp_min(1e-6)
    return [round(value, 6) for value in (delta_norm / base_norm).cpu().tolist()]


def _extract_first_hidden(conditioning, input_name):
    if conditioning is None or len(conditioning) == 0:
        raise RuntimeError(f"{input_name} is empty.")
    first_entry = conditioning[0]
    if not isinstance(first_entry, (list, tuple)) or len(first_entry) < 2:
        raise RuntimeError(f"{input_name} is invalid. Expected CONDITIONING entries.")
    return ensure_rank3(first_entry[0], f"{input_name}[0].hidden")


def apply_qwen_slider_to_conditioning(
    base_conditioning,
    positive_concept_conditioning,
    negative_concept_conditioning,
    slider_weight,
    direction_mode="mean_token_delta",
    normalize_delta=True,
    delta_scale=1.0,
    clamp_delta_norm=0.0,
    debug_log=False,
):
    if base_conditioning is None or len(base_conditioning) == 0:
        raise RuntimeError("base_conditioning is empty.")

    positive_hidden = _extract_first_hidden(positive_concept_conditioning, "positive_concept_conditioning")
    negative_hidden = _extract_first_hidden(negative_concept_conditioning, "negative_concept_conditioning")

    if debug_log:
        LOGGER.info(
            "[AnimaQwenEmbedConceptSlider] start slider_weight=%s direction_mode=%s "
            "normalize_delta=%s delta_scale=%s clamp_delta_norm=%s base_entries=%s "
            "positive=%s negative=%s",
            slider_weight,
            direction_mode,
            normalize_delta,
            delta_scale,
            clamp_delta_norm,
            len(base_conditioning),
            _tensor_debug_summary(positive_hidden),
            _tensor_debug_summary(negative_hidden),
        )

    output = []
    for index, entry in enumerate(base_conditioning):
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            raise RuntimeError(f"base_conditioning[{index}] is invalid. Expected [hidden, metadata].")
        base_hidden = ensure_rank3(entry[0], f"base_conditioning[{index}].hidden")
        metadata = entry[1].copy() if isinstance(entry[1], dict) else {}

        result = apply_qwen_slider_to_tensor(
            base_hidden,
            positive_hidden,
            negative_hidden,
            slider_weight=slider_weight,
            direction_mode=direction_mode,
            normalize_delta=normalize_delta,
            delta_scale=delta_scale,
            clamp_delta_norm=clamp_delta_norm,
            return_direction=debug_log,
        )
        if debug_log:
            guided, direction, raw_delta = result
            effective_delta = _effective_delta_for_base(direction, base_hidden, slider_weight)
            LOGGER.info(
                "[AnimaQwenEmbedConceptSlider] entry=%s metadata_keys=%s base=%s raw_delta=%s "
                "direction=%s effective_delta=%s effective_delta_to_base_ratio=%s guided=%s",
                index,
                sorted(metadata.keys()),
                _tensor_debug_summary(base_hidden),
                _tensor_debug_summary(raw_delta),
                _tensor_debug_summary(direction),
                _tensor_debug_summary(effective_delta),
                _delta_to_base_ratio(effective_delta, base_hidden),
                _tensor_debug_summary(guided),
            )
        else:
            guided = result
        output.append([guided, metadata])
    return output
