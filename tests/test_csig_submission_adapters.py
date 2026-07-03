from __future__ import annotations

import csv
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import csig_submission_adapters as adapters


def _write_image(path: Path, value: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((16, 16, 3), value, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def _build_tiny_dataset(root: Path) -> tuple[Path, Path]:
    train_root = root / "Train"
    test_root = root / "Test_A"
    for cls in ["class_a", "class_b"]:
        for sample in ["S0001", "S0002"]:
            for view in range(5):
                _write_image(train_root / cls / sample / f"{view}.png", value=10 + view)
        for sample in ["S0101", "S0102"]:
            for view in range(5):
                _write_image(test_root / cls / sample / f"{view}.png", value=20 + view)
    return train_root, test_root


def test_build_manifest_tracks_groups_and_views(tmp_path: Path) -> None:
    train_root, test_root = _build_tiny_dataset(tmp_path)

    manifest = adapters.build_manifest(train_root=train_root, test_root=test_root)

    assert manifest.classes == ["class_a", "class_b"]
    assert len(manifest.train_images) == 20
    assert len(manifest.test_views) == 20
    assert manifest.groups == ["class_a/S0101", "class_a/S0102", "class_b/S0101", "class_b/S0102"]
    assert manifest.test_views[0].view == 0
    assert manifest.test_views[0].group == "class_a/S0101"


def test_export_manifest_csv_uses_external_tool_friendly_columns(tmp_path: Path) -> None:
    train_root, test_root = _build_tiny_dataset(tmp_path)
    manifest = adapters.build_manifest(train_root=train_root, test_root=test_root)
    out_csv = tmp_path / "manifest.csv"

    adapters.write_manifest_csv(manifest.test_views, out_csv)

    with out_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0].keys() >= {"group_folder", "class_name", "sample_id", "view", "image_path"}
    assert rows[0]["group_folder"] == "class_a/S0101"
    assert rows[0]["view"] == "0"
    assert Path(rows[0]["image_path"]).exists()


def test_convert_maps_to_submission_applies_group_scores_and_sparse_masks(tmp_path: Path) -> None:
    train_root, test_root = _build_tiny_dataset(tmp_path)
    manifest = adapters.build_manifest(train_root=train_root, test_root=test_root)
    maps_root = tmp_path / "maps"
    score_csv = tmp_path / "view_scores.csv"

    with score_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group_folder", "view", "score"])
        for view_item in manifest.test_views:
            score = 0.02 if view_item.group.endswith("S0101") else 0.95
            writer.writerow([view_item.group, view_item.view, score])
            arr = np.zeros((8, 8), dtype=np.float32)
            arr[2:4, 2:4] = score
            map_dir = maps_root / view_item.class_name / view_item.sample_id
            map_dir.mkdir(parents=True, exist_ok=True)
            np.save(map_dir / f"{view_item.view}.npy", arr)

    out_dir = tmp_path / "submission"
    zip_path = tmp_path / "submission.zip"
    adapters.convert_external_maps(
        manifest=manifest,
        maps_root=maps_root,
        output_dir=out_dir,
        zip_path=zip_path,
        view_scores_csv=score_csv,
        normal_score_threshold=0.05,
        mask_keep_percentile=90.0,
    )

    with (out_dir / "submission.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    scores = {row["group_folder"]: float(row["anomaly_score"]) for row in rows}
    assert scores["class_a/S0101"] < 0.05
    assert scores["class_a/S0102"] > 0.90

    normal_mask = cv2.imread(str(out_dir / "predicted_masks/class_a/S0101/0_mask.png"), cv2.IMREAD_GRAYSCALE)
    abnormal_mask = cv2.imread(str(out_dir / "predicted_masks/class_a/S0102/0_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert normal_mask.shape == (448, 448)
    assert int(normal_mask.max()) == 0
    assert int(abnormal_mask.max()) == 255
    assert float((abnormal_mask > 0).mean()) < 0.25

    with zipfile.ZipFile(zip_path) as zf:
        assert zf.testzip() is None
        assert "submission.csv" in zf.namelist()
        assert "predicted_masks/class_b/S0102/4_mask.png" in zf.namelist()
