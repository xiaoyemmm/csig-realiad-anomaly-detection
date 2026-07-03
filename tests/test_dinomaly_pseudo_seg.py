from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DINOMALY = ROOT / "code" / "dinomaly"
if str(DINOMALY) not in sys.path:
    sys.path.insert(0, str(DINOMALY))

import csig_pseudo_seg as pseudo_seg


def test_cutpaste_batch_uses_same_batch_source_and_returns_binary_mask() -> None:
    images = torch.zeros(2, 3, 32, 32)
    images[1].fill_(1.0)
    generator = torch.Generator().manual_seed(7)

    augmented, mask = pseudo_seg.make_cutpaste_batch(
        images,
        min_area=0.20,
        max_area=0.20,
        min_aspect=1.0,
        max_aspect=1.0,
        generator=generator,
    )

    assert augmented.shape == images.shape
    assert mask.shape == (2, 1, 32, 32)
    assert set(torch.unique(mask).tolist()).issubset({0.0, 1.0})
    assert float(mask.sum()) > 0
    assert float(((augmented - images).abs() * mask).sum()) > 0


def test_pseudo_seg_head_outputs_pixel_logits() -> None:
    head = pseudo_seg.PseudoSegHead(in_channels=1, hidden_channels=4)
    logits = head(torch.randn(2, 1, 24, 24))

    assert logits.shape == (2, 1, 24, 24)


def test_feature_anomaly_map_matches_requested_output_size() -> None:
    en = [torch.ones(2, 4, 4, 4)]
    de = [torch.zeros(2, 4, 4, 4)]

    amap = pseudo_seg.feature_anomaly_map(en, de, out_size=32)

    assert amap.shape == (2, 1, 32, 32)
    assert torch.isfinite(amap).all()


def test_composite_checkpoint_helpers_accept_legacy_and_seg_head_states() -> None:
    legacy = {"weight": torch.ones(1)}
    model_state, seg_state, meta = pseudo_seg.unpack_dinomaly_checkpoint(legacy)
    assert model_state is legacy
    assert seg_state is None
    assert meta == {}

    packed = pseudo_seg.pack_dinomaly_checkpoint(
        model_state={"m": torch.zeros(1)},
        seg_head_state={"s": torch.ones(1)},
        meta={"pseudo_seg_lambda": 0.2},
    )
    model_state, seg_state, meta = pseudo_seg.unpack_dinomaly_checkpoint(packed)
    assert set(model_state) == {"m"}
    assert set(seg_state or {}) == {"s"}
    assert meta["pseudo_seg_lambda"] == 0.2


def test_blend_anomaly_maps_uses_segmentation_alpha() -> None:
    seg = torch.full((1, 1, 2, 2), 0.8)
    recon = torch.full((1, 1, 2, 2), 0.2)

    blended = pseudo_seg.blend_anomaly_maps(seg, recon, alpha=0.75)

    assert torch.allclose(blended, torch.full((1, 1, 2, 2), 0.65))


def test_ensure_finite_loss_mentions_no_amp_for_nan() -> None:
    try:
        pseudo_seg.ensure_finite_loss(torch.tensor(float("nan")))
    except RuntimeError as exc:
        assert "--no-amp" in str(exc)
    else:
        raise AssertionError("NaN loss should raise a RuntimeError")


def test_amp_dtype_from_name_supports_bf16_and_fp16() -> None:
    assert pseudo_seg.amp_dtype_from_name("fp16") is torch.float16
    assert pseudo_seg.amp_dtype_from_name("bf16") is torch.bfloat16


def test_grad_scaler_is_disabled_for_bf16_amp() -> None:
    assert pseudo_seg.grad_scaler_enabled(amp=True, amp_dtype=torch.float16)
    assert not pseudo_seg.grad_scaler_enabled(amp=True, amp_dtype=torch.bfloat16)
    assert not pseudo_seg.grad_scaler_enabled(amp=False, amp_dtype=torch.float16)


def test_dinomaly_runner_exposes_amp_dtype_and_lr_env() -> None:
    runner = ROOT / "scripts" / "run_aboard_dinomaly_candidate.sh"
    text = runner.read_text(encoding="utf-8")

    assert 'AMP_DTYPE="${AMP_DTYPE:-fp16}"' in text
    assert 'LR="${LR:-2e-3}"' in text
    assert 'SAVE_EVERY="${SAVE_EVERY:-10000}"' in text
    assert 'MAX_NONFINITE_STEPS="${MAX_NONFINITE_STEPS:-0}"' in text
    assert '--amp-dtype "$AMP_DTYPE"' in text
    assert '--lr "$LR"' in text
    assert '--save_every "$SAVE_EVERY"' in text
    assert '--max_nonfinite_steps "$MAX_NONFINITE_STEPS"' in text
