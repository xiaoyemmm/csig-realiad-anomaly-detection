from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import dinov2_patchcore as pc


def test_global_heatmap_preserves_cross_image_scale() -> None:
    low = np.array([0.0, 0.01, 0.02, 0.03], dtype=np.float32)
    high = np.array([0.0, 0.30, 0.60, 0.90], dtype=np.float32)

    low_heat = pc.make_heatmap_global(
        low,
        patch_grid=2,
        image_size=2,
        clip_max=1.0,
        patch_blur=0.0,
        output_blur=0.0,
    )
    high_heat = pc.make_heatmap_global(
        high,
        patch_grid=2,
        image_size=2,
        clip_max=1.0,
        patch_blur=0.0,
        output_blur=0.0,
    )

    assert int(low_heat.max()) <= 8
    assert int(high_heat.max()) >= 225
    assert int(high_heat.max()) > int(low_heat.max()) * 20


def test_per_image_robust_norm_would_destroy_cross_image_scale() -> None:
    low = np.array([[0.0, 0.01], [0.02, 0.03]], dtype=np.float32)
    high = np.array([[0.0, 0.30], [0.60, 0.90]], dtype=np.float32)

    low_old = pc.robust_norm(low)
    high_old = pc.robust_norm(high)

    assert int(low_old.max()) == 255
    assert int(high_old.max()) == 255


def test_resolve_heatmap_scale_uses_class_view_dist_stats() -> None:
    dist_stats = {
        "cls_a__2": {
            "p50": 0.10,
            "p90": 0.30,
            "p99_5": 1.20,
        }
    }

    global_scale, global_lo = pc.resolve_heatmap_scale(
        "cls_a",
        2,
        dist_stats,
        normalization="global",
        scale_multiplier=1.5,
        baseline_blend=0.25,
    )

    assert math.isclose(global_scale, 1.80, rel_tol=1e-6)
    assert math.isclose(global_lo, 0.15, rel_tol=1e-6)


def test_resolve_heatmap_scale_global_requires_stats() -> None:
    try:
        pc.resolve_heatmap_scale(
            "cls_a",
            2,
            {},
            normalization="global",
            scale_multiplier=1.0,
            baseline_blend=1.0,
        )
    except ValueError as exc:
        assert "missing dist_stats" in str(exc)
    else:
        raise AssertionError("global heatmap normalization should require dist_stats")


def test_resolve_heatmap_scale_per_image_explicitly_keeps_legacy_fallback() -> None:
    assert pc.resolve_heatmap_scale(
        "cls_a",
        2,
        {},
        normalization="per_image",
        scale_multiplier=1.0,
        baseline_blend=1.0,
    ) == (None, None)


def test_global_heatmap_mode_auto_computes_dist_stats_when_building_memory() -> None:
    assert pc.should_compute_dist_stats("global", save_dist_stats=False, raw_only=False) is True


def test_raw_only_global_heatmap_does_not_try_to_compute_dist_stats() -> None:
    assert pc.should_compute_dist_stats("global", save_dist_stats=False, raw_only=True) is False


def test_score_transform_none_keeps_raw_dynamic_range() -> None:
    raw_scores = [0.05, 0.5, 1.5]
    transformed = [pc.transform_score(x, scale=0.5, mode="none") for x in raw_scores]

    assert transformed == raw_scores


def test_score_transform_exp_is_available_but_compresses_range() -> None:
    low = pc.transform_score(0.5, scale=0.5, mode="exp")
    high = pc.transform_score(1.5, scale=0.5, mode="exp")

    assert math.isclose(low, 1.0 - math.exp(-1.0), rel_tol=1e-6)
    assert math.isclose(high, 1.0 - math.exp(-3.0), rel_tol=1e-6)
    assert (high - low) < 0.4


def test_kcenter_greedy_keeps_extreme_coverage_points() -> None:
    patches = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.0],
            [5.0, 0.0],
            [10.0, 0.0],
            [10.1, 0.0],
        ],
        dtype=np.float32,
    )
    chosen = pc.kcenter_greedy(patches, n=3, seed=0)

    assert chosen.shape == (3, 2)
    assert any(np.allclose(row, [0.0, 0.0]) for row in chosen)
    assert any(np.allclose(row, [5.0, 0.0]) for row in chosen)
    assert any(np.allclose(row, [10.0, 0.0]) or np.allclose(row, [10.1, 0.0]) for row in chosen)


def test_normalize_layer_indices_parses_int_csv_and_n_last() -> None:
    assert pc.normalize_layer_indices("last") == "last"
    assert pc.normalize_layer_indices("4,8,11") == (4, 8, 11)
    assert pc.normalize_layer_indices("3") == 3


def test_dist_stats_uses_leave_one_out_nearest_distance() -> None:
    # Four orthogonal-ish unit vectors. If self matches are not excluded, p99 is ~0.
    # Correct leave-one-out self-distance is > 0 because every query must match a different patch.
    bank = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
            [0.0, -1.0],
        ],
        dtype=np.float32,
    )
    stats = pc.compute_dist_stats(bank, torch.device("cpu"), max_samples=4, chunk=4)

    assert stats["p99"] > 1.5
    assert stats["p99_5"] > 1.5
