from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def amp_dtype_from_name(name: str) -> torch.dtype:
    key = name.lower().strip()
    if key == "fp16":
        return torch.float16
    if key == "bf16":
        return torch.bfloat16
    raise ValueError(f"unsupported amp dtype: {name}")


def grad_scaler_enabled(amp: bool, amp_dtype: torch.dtype) -> bool:
    return bool(amp and amp_dtype is torch.float16)


class PseudoSegHead(nn.Module):
    """Tiny two-convolution head that calibrates Dinomaly residual maps."""

    def __init__(self, in_channels: int = 1, hidden_channels: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def feature_anomaly_map(
    encoder_features: Sequence[torch.Tensor],
    decoder_features: Sequence[torch.Tensor],
    out_size: int | tuple[int, int],
) -> torch.Tensor:
    if isinstance(out_size, int):
        size = (out_size, out_size)
    else:
        size = out_size
    maps: list[torch.Tensor] = []
    for enc, dec in zip(encoder_features, decoder_features):
        layer_map = 1.0 - F.cosine_similarity(enc, dec, dim=1)
        layer_map = layer_map.unsqueeze(1)
        if layer_map.shape[-2:] != size:
            layer_map = F.interpolate(layer_map, size=size, mode="bilinear", align_corners=True)
        maps.append(layer_map)
    if not maps:
        raise ValueError("feature_anomaly_map requires at least one encoder/decoder feature pair")
    return torch.cat(maps, dim=1).mean(dim=1, keepdim=True)


def _rand_float(generator: torch.Generator | None, low: float, high: float) -> float:
    value = float(torch.rand((), generator=generator).item())
    return low + (high - low) * value


def _rand_int(generator: torch.Generator | None, low: int, high_exclusive: int) -> int:
    if high_exclusive <= low:
        return low
    return int(torch.randint(low, high_exclusive, (1,), generator=generator).item())


def make_cutpaste_batch(
    images: torch.Tensor,
    min_area: float = 0.02,
    max_area: float = 0.15,
    min_aspect: float = 0.3,
    max_aspect: float = 3.3,
    probability: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if images.ndim != 4:
        raise ValueError(f"images must be BCHW, got shape={tuple(images.shape)}")
    batch, _channels, height, width = images.shape
    if batch <= 0:
        raise ValueError("images batch must not be empty")

    augmented = images.clone()
    mask = torch.zeros((batch, 1, height, width), dtype=images.dtype, device=images.device)
    sources = images.roll(shifts=1, dims=0) if batch > 1 else images

    min_area = max(1.0 / float(height * width), min(min_area, max_area))
    max_area = max(min_area, max_area)
    min_aspect = max(min_aspect, 1e-3)
    max_aspect = max(max_aspect, min_aspect)

    for idx in range(batch):
        if _rand_float(generator, 0.0, 1.0) > probability:
            continue

        area = _rand_float(generator, min_area, max_area) * float(height * width)
        log_aspect = _rand_float(generator, math.log(min_aspect), math.log(max_aspect))
        aspect = math.exp(log_aspect)
        patch_h = max(1, min(height, int(round(math.sqrt(area / aspect)))))
        patch_w = max(1, min(width, int(round(math.sqrt(area * aspect)))))

        dst_y = _rand_int(generator, 0, height - patch_h + 1)
        dst_x = _rand_int(generator, 0, width - patch_w + 1)
        src_y = _rand_int(generator, 0, height - patch_h + 1)
        src_x = _rand_int(generator, 0, width - patch_w + 1)

        augmented[idx, :, dst_y:dst_y + patch_h, dst_x:dst_x + patch_w] = (
            sources[idx, :, src_y:src_y + patch_h, src_x:src_x + patch_w]
        )
        mask[idx, :, dst_y:dst_y + patch_h, dst_x:dst_x + patch_w] = 1.0

    return augmented, mask


def blend_anomaly_maps(seg_prob: torch.Tensor, recon_norm: torch.Tensor, alpha: float) -> torch.Tensor:
    alpha = max(0.0, min(1.0, float(alpha)))
    return torch.clamp(seg_prob, 0.0, 1.0) * alpha + torch.clamp(recon_norm, 0.0, 1.0) * (1.0 - alpha)


def ensure_finite_loss(loss: torch.Tensor) -> None:
    if not bool(torch.isfinite(loss.detach()).all().item()):
        raise RuntimeError(
            "Non-finite Dinomaly training loss detected; rerun with --amp-dtype bf16 "
            "or --no-amp."
        )


def pack_dinomaly_checkpoint(
    model_state: Mapping[str, Any],
    seg_head_state: Mapping[str, Any] | None = None,
    meta: Mapping[str, Any] | None = None,
) -> Mapping[str, Any]:
    if seg_head_state is None:
        return model_state
    return {
        "model": dict(model_state),
        "seg_head": dict(seg_head_state),
        "meta": dict(meta or {}),
    }


def unpack_dinomaly_checkpoint(state: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any] | None, Mapping[str, Any]]:
    if isinstance(state, Mapping) and "model" in state and isinstance(state["model"], Mapping):
        seg_state = state.get("seg_head")
        return state["model"], seg_state if isinstance(seg_state, Mapping) else None, state.get("meta", {})
    return state, None, {}
