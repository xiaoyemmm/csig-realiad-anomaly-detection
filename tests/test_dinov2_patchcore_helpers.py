import importlib.util
from pathlib import Path

import numpy as np

MODULE_PATH = Path(__file__).resolve().parents[1] / "code" / "dinov2_patchcore.py"
spec = importlib.util.spec_from_file_location("dinov2_patchcore", MODULE_PATH)
dpc = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(dpc)


def test_parse_int_list_accepts_empty_and_commas():
    assert dpc.parse_int_list(None) is None
    assert dpc.parse_int_list("") is None
    assert dpc.parse_int_list("2,5,11") == [2, 5, 11]


def test_feature_cache_tag_changes_for_layers_and_scales():
    assert dpc.feature_cache_tag("dinov2_vitb14", 448, 32, None, [1.0]) == "dinov2_vitb14__s448__g32"
    assert dpc.feature_cache_tag("dinov2_vitb14", 448, 32, [5, 11], [0.75, 1.0]) == "dinov2_vitb14__s448__g32__layers5-11__scales0p75-1"


def test_patch_grid_auto_uses_native_vit14_grid_for_768_input():
    assert dpc.model_input_size_for_scale(768, 1.0) == 770
    assert dpc.resolve_patch_grid("auto", model_size=768) == 55
    assert dpc.resolve_patch_grid("32", model_size=768) == 32


def test_rp_coreset_samples_multiple_projection_buckets():
    # Two very separated feature groups. A projection-bucket coreset should not
    # collapse to only one group when k is small.
    left = np.tile(np.array([1.0, 0.0], dtype=np.float32), (20, 1))
    right = np.tile(np.array([-1.0, 0.0], dtype=np.float32), (20, 1))
    features = np.concatenate([left, right], axis=0)

    selected = dpc.select_memory_bank(
        features,
        max_patches=6,
        method="rp_coreset",
        rng=np.random.default_rng(123),
        coreset_proj_dim=4,
        coreset_buckets=16,
    )

    assert selected.shape == (6, 2)
    assert np.any(selected[:, 0] > 0.5)
    assert np.any(selected[:, 0] < -0.5)


def test_inverse_tta_restores_distance_grid_orientation():
    grid = np.arange(9, dtype=np.float32).reshape(3, 3)
    assert np.array_equal(dpc.inverse_tta_grid(np.fliplr(grid), "hflip"), grid)
    assert np.array_equal(dpc.inverse_tta_grid(np.flipud(grid), "vflip"), grid)
    assert np.array_equal(dpc.inverse_tta_grid(np.rot90(grid, 2), "rot180"), grid)


def test_should_build_model_and_memory_false_for_raw_only():
    assert dpc.should_build_model_and_memory(load_raw_distances=True, raw_only=True) is False
    assert dpc.should_build_model_and_memory(load_raw_distances=True, raw_only=False) is True
    assert dpc.should_build_model_and_memory(load_raw_distances=False, raw_only=True) is True
