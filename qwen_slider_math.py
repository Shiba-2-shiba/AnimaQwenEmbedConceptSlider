import torch


EPS = 1e-6
DIRECTION_MODES = ["mean_token_delta", "aligned_sequence_delta"]
TOKEN_TARGET_MODES = ["all", "prefix", "suffix", "center", "range", "soft_prefix_decay"]


def ensure_rank3(tensor, name):
    if not torch.is_tensor(tensor):
        raise RuntimeError(f"{name} must be a tensor, got {type(tensor)}.")
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 3:
        raise RuntimeError(f"{name} must have rank 2 or 3, got rank {tensor.ndim}.")
    if tensor.shape[0] < 1 or tensor.shape[1] < 1 or tensor.shape[2] < 1:
        raise RuntimeError(f"{name} must be non-empty, got shape {tuple(tensor.shape)}.")
    return tensor


def align_tokens(tensor, token_count):
    if tensor.shape[1] == token_count:
        return tensor
    if tensor.shape[1] > token_count:
        return tensor[:, :token_count, :]

    pad = torch.zeros(
        tensor.shape[0],
        token_count - tensor.shape[1],
        tensor.shape[2],
        dtype=tensor.dtype,
        device=tensor.device,
    )
    return torch.cat((tensor, pad), dim=1)


def match_batch(tensor, batch_size, name):
    if tensor.shape[0] == batch_size:
        return tensor
    if tensor.shape[0] == 1:
        return tensor.expand(batch_size, -1, -1)
    raise RuntimeError(f"{name} batch mismatch: got {tensor.shape[0]}, expected {batch_size}.")


def normalize_or_clamp_delta(delta, normalize_delta=True, clamp_delta_norm=0.0):
    normalize_delta = bool(normalize_delta)
    clamp_delta_norm = float(clamp_delta_norm)
    if clamp_delta_norm < 0.0:
        raise RuntimeError(f"clamp_delta_norm must be >= 0.0, got {clamp_delta_norm}.")

    flat = delta.flatten(start_dim=1)
    norm = flat.norm(dim=1).view(delta.shape[0], *([1] * (delta.ndim - 1)))

    if normalize_delta:
        return delta / norm.clamp_min(EPS)
    if clamp_delta_norm > 0.0:
        scale = (clamp_delta_norm / norm.clamp_min(EPS)).clamp(max=1.0)
        return delta * scale
    return delta


def _clamp_ratio(value, name):
    value = float(value)
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def build_token_mask(
    base_hidden,
    target_mode="all",
    target_ratio=0.35,
    target_start_ratio=0.0,
    target_end_ratio=1.0,
    mask_floor=0.0,
):
    base_hidden = ensure_rank3(base_hidden, "base_hidden")
    if target_mode not in TOKEN_TARGET_MODES:
        raise RuntimeError(
            f"Unsupported target_mode: {target_mode}. Expected one of {', '.join(TOKEN_TARGET_MODES)}."
        )

    batch_size, seq_len, _ = base_hidden.shape
    pos = torch.linspace(0.0, 1.0, steps=seq_len, dtype=base_hidden.dtype, device=base_hidden.device)

    if target_mode == "all":
        weights = torch.ones(seq_len, dtype=base_hidden.dtype, device=base_hidden.device)
    elif target_mode == "prefix":
        end = _clamp_ratio(target_ratio, "target_ratio")
        weights = (pos <= end).to(dtype=base_hidden.dtype)
    elif target_mode == "suffix":
        start = 1.0 - _clamp_ratio(target_ratio, "target_ratio")
        weights = (pos >= start).to(dtype=base_hidden.dtype)
    elif target_mode == "center":
        ratio = _clamp_ratio(target_ratio, "target_ratio")
        start = 0.5 - ratio / 2.0
        end = 0.5 + ratio / 2.0
        weights = ((pos >= start) & (pos <= end)).to(dtype=base_hidden.dtype)
    elif target_mode == "range":
        start = _clamp_ratio(target_start_ratio, "target_start_ratio")
        end = _clamp_ratio(target_end_ratio, "target_end_ratio")
        if end < start:
            start, end = end, start
        weights = ((pos >= start) & (pos <= end)).to(dtype=base_hidden.dtype)
    else:
        tau = max(EPS, _clamp_ratio(target_ratio, "target_ratio"))
        weights = torch.exp(-pos / tau)
        weights = weights / weights.max().clamp_min(EPS)

    mask_floor = _clamp_ratio(mask_floor, "mask_floor")
    if mask_floor > 0.0:
        weights = mask_floor + (1.0 - mask_floor) * weights

    return weights.view(1, seq_len, 1).expand(batch_size, -1, -1)


def build_qwen_direction(
    base,
    positive,
    negative,
    direction_mode="mean_token_delta",
    normalize_delta=True,
    delta_scale=1.0,
    clamp_delta_norm=0.0,
    return_debug=False,
):
    base = ensure_rank3(base, "base_hidden")
    positive = ensure_rank3(positive, "positive_hidden").to(device=base.device, dtype=base.dtype)
    negative = ensure_rank3(negative, "negative_hidden").to(device=base.device, dtype=base.dtype)

    if positive.shape[2] != base.shape[2] or negative.shape[2] != base.shape[2]:
        raise RuntimeError(
            "Qwen hidden dim mismatch: "
            f"base={base.shape[2]}, positive={positive.shape[2]}, negative={negative.shape[2]}."
        )

    if direction_mode not in DIRECTION_MODES:
        raise RuntimeError(
            f"Unsupported direction_mode: {direction_mode}. Expected one of {', '.join(DIRECTION_MODES)}."
        )

    delta_scale = float(delta_scale)
    if delta_scale < 0.0:
        raise RuntimeError(f"delta_scale must be >= 0.0, got {delta_scale}.")

    positive = match_batch(positive, base.shape[0], "positive_hidden")
    negative = match_batch(negative, base.shape[0], "negative_hidden")

    if direction_mode == "mean_token_delta":
        raw_delta = positive.mean(dim=1, keepdim=True) - negative.mean(dim=1, keepdim=True)
    else:
        positive = align_tokens(positive, base.shape[1])
        negative = align_tokens(negative, base.shape[1])
        raw_delta = positive - negative

    direction = normalize_or_clamp_delta(raw_delta, normalize_delta, clamp_delta_norm) * delta_scale
    if return_debug:
        return direction, raw_delta
    return direction


def apply_qwen_slider_to_tensor(
    base,
    positive,
    negative,
    slider_weight,
    direction_mode="mean_token_delta",
    normalize_delta=True,
    delta_scale=1.0,
    clamp_delta_norm=0.0,
    target_mode=None,
    target_ratio=0.35,
    target_start_ratio=0.0,
    target_end_ratio=1.0,
    mask_floor=0.0,
    return_direction=False,
):
    base = ensure_rank3(base, "base_hidden")
    direction_result = build_qwen_direction(
        base,
        positive,
        negative,
        direction_mode=direction_mode,
        normalize_delta=normalize_delta,
        delta_scale=delta_scale,
        clamp_delta_norm=clamp_delta_norm,
        return_debug=return_direction,
    )
    if return_direction:
        direction, raw_delta = direction_result
    else:
        direction = direction_result
    applied_direction = direction
    if target_mode is not None and target_mode != "all":
        token_mask = build_token_mask(
            base,
            target_mode=target_mode,
            target_ratio=target_ratio,
            target_start_ratio=target_start_ratio,
            target_end_ratio=target_end_ratio,
            mask_floor=mask_floor,
        )
        applied_direction = token_mask * direction
    guided = base + float(slider_weight) * applied_direction
    if return_direction:
        return guided, direction, raw_delta
    return guided
