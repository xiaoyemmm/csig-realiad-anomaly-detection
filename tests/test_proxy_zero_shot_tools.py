from __future__ import annotations

import importlib.util
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


proxy_holdout_split = _load("proxy_holdout_split", "code/proxy_holdout_split.py")
pseudo_defect_dataset = _load("pseudo_defect_dataset", "code/pseudo_defect_dataset.py")
evaluate_proxy_masks = _load("evaluate_proxy_masks", "code/evaluate_proxy_masks.py")
proxy_oracle_diff_baseline = _load("proxy_oracle_diff_baseline", "code/proxy_oracle_diff_baseline.py")
proxy_csig_layout = _load("proxy_csig_layout", "code/proxy_csig_layout.py")
aboard_proxy = _load("aboard_proxy", "code/aboard_proxy_validation.py")

make_split = proxy_holdout_split.make_split
make_seen_split = proxy_holdout_split.make_seen_split
random_blob_mask = pseudo_defect_dataset.random_blob_mask
average_precision = evaluate_proxy_masks.average_precision
f1_max = evaluate_proxy_masks.f1_max
roc_auc = evaluate_proxy_masks.roc_auc
evaluate_candidate = evaluate_proxy_masks.evaluate_candidate
normalize_map = proxy_oracle_diff_baseline.normalize_map
export_seen_train_root = proxy_csig_layout.export_seen_train_root
export_proxy_test_root = proxy_csig_layout.export_proxy_test_root
remap_predictions = proxy_csig_layout.remap_predictions
adapt_aboard_submission_to_proxy = aboard_proxy.adapt_aboard_submission_to_proxy
contest_like_score = aboard_proxy.contest_like_score


def _write_view_set(root: Path, class_name: str, sample: str) -> None:
    sample_dir = root / class_name / sample
    sample_dir.mkdir(parents=True, exist_ok=True)
    img = np.full((32, 32, 3), 127, np.uint8)
    for view in range(5):
        cv2.imwrite(str(sample_dir / f"{view}.png"), img)


def test_make_split_uses_class_holdout(tmp_path: Path) -> None:
    train_root = tmp_path / "Train"
    for class_name in ["a", "b", "c", "d"]:
        _write_view_set(train_root, class_name, "S0001")

    split = make_split(train_root, holdout_count=2, seed=7)

    assert split["class_count"] == 4
    assert len(split["holdout_classes"]) == 2
    assert not (set(split["holdout_classes"]) & set(split["train_classes"]))
    assert set(split["sample_counts"].values()) == {1}


def test_make_seen_split_uses_all_classes_for_aboard_proxy(tmp_path: Path) -> None:
    train_root = tmp_path / "Train"
    for class_name in ["a", "b", "c"]:
        _write_view_set(train_root, class_name, "S0001")

    split = make_seen_split(train_root, seed=11)

    assert split["protocol"] == "aboard_seen"
    assert split["class_count"] == 3
    assert split["holdout_count"] == 3
    assert split["train_classes"] == ["a", "b", "c"]
    assert split["holdout_classes"] == ["a", "b", "c"]


def test_random_blob_mask_is_nonempty() -> None:
    mask = random_blob_mask(128, 128, __import__("random").Random(1), 0.01, 0.02)
    assert mask.shape == (128, 128)
    assert mask.dtype == np.uint8
    assert mask.max() == 255
    assert mask.sum() > 0


def test_metric_helpers_perfect_scores() -> None:
    y_true = np.array([0, 0, 1, 1], dtype=np.uint8)
    y_score = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float32)

    assert roc_auc(y_true, y_score) == 1.0
    assert average_precision(y_true, y_score) == 1.0
    assert f1_max(y_true, y_score) == 1.0


def test_proxy_evaluator_requires_pseudo_prediction_path(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    (dataset / "masks" / "class_a" / "S0001").mkdir(parents=True)
    gt = np.zeros((16, 16), np.uint8)
    gt[4:8, 4:8] = 255
    cv2.imwrite(str(dataset / "masks" / "class_a" / "S0001" / "0_defect0_mask.png"), gt)

    pred_root = tmp_path / "pred"
    legacy = pred_root / "predicted_masks" / "class_a" / "S0001"
    legacy.mkdir(parents=True)
    cv2.imwrite(str(legacy / "0_mask.png"), gt)

    rows = [
        {
            "mask": "class_a/S0001/0_defect0_mask.png",
            "prediction_mask": "class_a/S0001/0_defect0_mask.png",
            "label": "1",
            "class_name": "class_a",
            "sample_id": "S0001",
            "view": "0",
        }
    ]

    strict = evaluate_candidate(rows, dataset, pred_root, max_pixels=0, seed=1)
    legacy_ok = evaluate_candidate(rows, dataset, pred_root, max_pixels=0, seed=1, allow_legacy_view_paths=True)

    assert strict["missing_predictions"] == 1
    assert legacy_ok["missing_predictions"] == 0


def test_oracle_diff_normalize_map_handles_constant_input() -> None:
    arr = np.zeros((8, 8), dtype=np.float32)
    mask = normalize_map(arr)

    assert mask.shape == (8, 8)
    assert mask.dtype == np.uint8
    assert int(mask.max()) == 0


def test_proxy_csig_layout_exports_seen_train_only(tmp_path: Path) -> None:
    train_root = tmp_path / "Train"
    _write_view_set(train_root, "seen", "S0001")
    _write_view_set(train_root, "holdout", "S0001")
    split_json = tmp_path / "split.json"
    split_json.write_text(
        '{"train_classes":["seen"],"holdout_classes":["holdout"]}',
        encoding="utf-8",
    )

    out = tmp_path / "seen_train"
    export_seen_train_root(train_root, split_json, out, copy=True)

    assert (out / "seen" / "S0001" / "0.png").exists()
    assert not (out / "holdout").exists()


def test_proxy_csig_layout_remaps_predictions(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    images = dataset / "images" / "class_a" / "S0001"
    images.mkdir(parents=True)
    img = np.full((16, 16, 3), 127, np.uint8)
    cv2.imwrite(str(images / "0_defect0.png"), img)
    manifest = dataset / "manifest.csv"
    manifest.write_text(
        "image,reference_image,mask,prediction_mask,label,class_name,sample_id,view,defect_type\n"
        "class_a/S0001/0_defect0.png,class_a/S0001/0_normal.png,class_a/S0001/0_defect0_mask.png,class_a/S0001/0_defect0_mask.png,1,class_a,S0001,0,scratch\n",
        encoding="utf-8",
    )

    proxy_test = tmp_path / "proxy_test"
    mapping = tmp_path / "mapping.csv"
    export_proxy_test_root(dataset, manifest, proxy_test, mapping, copy=True)
    assert len(list(proxy_test.glob("class_a/*/0.png"))) == 1

    row = next(csv.DictReader(mapping.open("r", encoding="utf-8")))
    raw = tmp_path / "raw" / "predicted_masks" / "class_a" / row["proxy_sample_id"]
    raw.mkdir(parents=True)
    mask = np.full((16, 16), 255, np.uint8)
    cv2.imwrite(str(raw / "0_mask.png"), mask)

    remapped = tmp_path / "remapped"
    remap_predictions(mapping, tmp_path / "raw", remapped)

    assert (remapped / "predicted_masks" / "class_a" / "S0001" / "0_defect0_mask.png").exists()


def test_prediction_path_prefers_manifest_aligned_mask(tmp_path: Path) -> None:
    row = {
        "prediction_mask": "class_a/S0001/0_defect0_mask.png",
        "mask": "class_a/S0001/0_defect0_mask.png",
        "class_name": "class_a",
        "sample_id": "S0001",
        "view": "0",
    }
    aligned = tmp_path / "predicted_masks" / row["prediction_mask"]
    aligned.parent.mkdir(parents=True, exist_ok=True)
    aligned.write_bytes(b"x")

    assert evaluate_proxy_masks.prediction_path(tmp_path, row) == aligned


def test_prediction_path_does_not_use_legacy_submission_layout_by_default(tmp_path: Path) -> None:
    row = {
        "prediction_mask": "class_a/S0001/0_defect0_mask.png",
        "mask": "class_a/S0001/0_defect0_mask.png",
        "class_name": "class_a",
        "sample_id": "S0001",
        "view": "0",
    }
    legacy = tmp_path / "predicted_masks" / "class_a" / "S0001" / "0_mask.png"
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_bytes(b"x")

    assert evaluate_proxy_masks.prediction_path(tmp_path, row) is None
    assert evaluate_proxy_masks.prediction_path(tmp_path, row, allow_legacy_view_paths=True) == legacy


def test_adapt_aboard_submission_to_proxy_expands_view_mask_to_manifest_variants(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "image,reference_image,mask,prediction_mask,label,class_name,sample_id,view,defect_type\n"
        "class_a/S0001/0_normal.png,class_a/S0001/0_normal.png,class_a/S0001/0_normal_mask.png,class_a/S0001/0_normal_mask.png,0,class_a,S0001,0,normal\n"
        "class_a/S0001/0_defect0.png,class_a/S0001/0_normal.png,class_a/S0001/0_defect0_mask.png,class_a/S0001/0_defect0_mask.png,1,class_a,S0001,0,scratch\n",
        encoding="utf-8",
    )
    aboard = tmp_path / "aboard"
    mask_dir = aboard / "predicted_masks" / "class_a" / "S0001"
    mask_dir.mkdir(parents=True)
    mask = np.full((16, 16), 255, np.uint8)
    cv2.imwrite(str(mask_dir / "0_mask.png"), mask)

    out = tmp_path / "proxy_pred"
    missing = adapt_aboard_submission_to_proxy(aboard, manifest, out)

    assert missing == 0
    assert (out / "predicted_masks" / "class_a" / "S0001" / "0_normal_mask.png").exists()
    assert (out / "predicted_masks" / "class_a" / "S0001" / "0_defect0_mask.png").exists()


def test_contest_like_score_combines_image_and_pixel_metrics() -> None:
    row = {
        "pixel_auroc": 0.9,
        "pixel_ap": 0.5,
        "pixel_f1max": 0.4,
        "image_auroc": 0.8,
        "image_ap": 0.7,
    }

    scores = contest_like_score(row)

    assert scores["s_cls"] == 75.0
    assert scores["s_seg"] == 60.0
    assert scores["proxy_score"] == 52.5
