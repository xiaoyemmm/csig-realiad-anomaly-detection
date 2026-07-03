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

import postprocess_submission_masks as post
import score_mask_fusion as fusion


def _write_mask(path: Path, value: int = 0, blob: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((448, 448), value, dtype=np.uint8)
    if blob:
        img[100:160, 100:160] = 240
    cv2.imwrite(str(path), img)


def _write_output(root: Path, score: float, mask_value: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with (root / "submission.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group_folder", "anomaly_score"])
        writer.writerow(["class_a/S0001", score])
    for view in range(5):
        _write_mask(root / "predicted_masks" / "class_a" / "S0001" / f"{view}_mask.png", mask_value + view)


def test_score_mask_fusion_copies_scores_from_score_source_and_masks_from_mask_source(tmp_path: Path) -> None:
    score_root = tmp_path / "score_src"
    mask_root = tmp_path / "mask_src"
    out_root = tmp_path / "out"
    zip_path = tmp_path / "fused.zip"
    _write_output(score_root, score=0.97, mask_value=10)
    _write_output(mask_root, score=0.12, mask_value=120)

    fusion.fuse_score_and_masks(score_root, mask_root, out_root, zip_path)

    with (out_root / "submission.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows == [{"group_folder": "class_a/S0001", "anomaly_score": "0.97"}]

    mask = cv2.imread(str(out_root / "predicted_masks/class_a/S0001/3_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert int(mask[0, 0]) == 123
    with zipfile.ZipFile(zip_path) as zf:
        assert zf.testzip() is None
        assert "submission.csv" in zf.namelist()
        assert "predicted_masks/class_a/S0001/4_mask.png" in zf.namelist()


def test_postprocess_view_gate_suppresses_low_confidence_views_and_keeps_strong_blob(tmp_path: Path) -> None:
    source = tmp_path / "source"
    out = tmp_path / "out"
    _write_output(source, score=0.90, mask_value=0)
    _write_mask(source / "predicted_masks/class_a/S0001/0_mask.png", value=3)
    _write_mask(source / "predicted_masks/class_a/S0001/1_mask.png", value=2)
    _write_mask(source / "predicted_masks/class_a/S0001/2_mask.png", value=0, blob=True)
    _write_mask(source / "predicted_masks/class_a/S0001/3_mask.png", value=4)
    _write_mask(source / "predicted_masks/class_a/S0001/4_mask.png", value=1)

    post.postprocess_submission(
        source_root=source,
        output_dir=out,
        zip_path=tmp_path / "post.zip",
        score_gate=0.05,
        view_gate_ratio=0.50,
        min_component_area=100,
        open_kernel=3,
        close_kernel=3,
        blur_sigma=0.0,
        gamma=1.0,
    )

    suppressed = cv2.imread(str(out / "predicted_masks/class_a/S0001/0_mask.png"), cv2.IMREAD_GRAYSCALE)
    kept = cv2.imread(str(out / "predicted_masks/class_a/S0001/2_mask.png"), cv2.IMREAD_GRAYSCALE)

    assert int(suppressed.max()) == 0
    assert int(kept.max()) >= 200
    assert int((kept > 0).sum()) >= 3000


def test_postprocess_mask_preserves_global_normalized_low_dynamic_range() -> None:
    mask = np.zeros((448, 448), dtype=np.float32)
    mask[100:160, 100:160] = 0.12

    processed = post.postprocess_mask(
        mask,
        min_component_area=0,
        open_kernel=0,
        close_kernel=0,
        blur_sigma=0.0,
        gamma=1.0,
    )

    assert float(processed.max()) <= 0.13
