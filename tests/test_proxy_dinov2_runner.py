from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import proxy_dinov2_runner as runner


def _write_img(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((32, 32, 3), value, dtype=np.uint8))


def test_materialize_proxy_as_multiview_samples_repeats_target_view(tmp_path: Path) -> None:
    dataset = tmp_path / "proxy"
    _write_img(dataset / "images/class_a/S0001/2_defect0.png", 120)
    manifest = dataset / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image", "reference_image", "mask", "prediction_mask", "label", "class_name", "sample_id", "view", "defect_type"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "image": "class_a/S0001/2_defect0.png",
                "reference_image": "class_a/S0001/2_normal.png",
                "mask": "class_a/S0001/2_defect0_mask.png",
                "prediction_mask": "class_a/S0001/2_defect0_mask.png",
                "label": "1",
                "class_name": "class_a",
                "sample_id": "S0001",
                "view": "2",
                "defect_type": "scratch",
            }
        )

    rows = runner.materialize_proxy_as_multiview_samples(manifest, dataset, tmp_path / "test_root")

    assert rows[0].proxy_group == "class_a/S0001__v2__defect0"
    sample = tmp_path / "test_root/class_a/S0001__v2__defect0"
    assert all((sample / f"{view}.png").exists() for view in range(5))
    assert int(cv2.imread(str(sample / "2.png"), cv2.IMREAD_GRAYSCALE)[0, 0]) == 120
    assert int(cv2.imread(str(sample / "0.png"), cv2.IMREAD_GRAYSCALE)[0, 0]) == 120


def test_adapt_predictions_back_to_proxy_paths(tmp_path: Path) -> None:
    pred_root = tmp_path / "pred"
    mask = pred_root / "predicted_masks/class_a/S0001__v2__defect0/2_mask.png"
    mask.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(mask), np.full((448, 448), 77, dtype=np.uint8))
    rows = [
        runner.ProxyRow(
            proxy_group="class_a/S0001__v2__defect0",
            class_name="class_a",
            sample_id="S0001",
            view=2,
            prediction_mask="class_a/S0001/2_defect0_mask.png",
        )
    ]

    copied = runner.adapt_predictions_back_to_proxy(rows, pred_root, tmp_path / "adapted")

    assert copied == 1
    out = tmp_path / "adapted/predicted_masks/class_a/S0001/2_defect0_mask.png"
    assert out.exists()
    assert int(cv2.imread(str(out), cv2.IMREAD_GRAYSCALE)[0, 0]) == 77


def test_select_proxy_rows_for_dinov2_limits_matches_materialized_layout(tmp_path: Path) -> None:
    for cls in ["a_class", "b_class"]:
        for sample in ["S0001__v0__normal", "S0001__v0__defect0"]:
            (tmp_path / "test_root" / cls / sample).mkdir(parents=True)
    rows = [
        runner.ProxyRow("a_class/S0001__v0__defect0", "a_class", "S0001", 0, "a_class/S0001/0_defect0_mask.png"),
        runner.ProxyRow("a_class/S0001__v0__normal", "a_class", "S0001", 0, "a_class/S0001/0_normal_mask.png"),
        runner.ProxyRow("b_class/S0001__v0__defect0", "b_class", "S0001", 0, "b_class/S0001/0_defect0_mask.png"),
    ]

    selected = runner.select_proxy_rows_for_dinov2_limits(
        rows,
        tmp_path / "test_root",
        limit_classes=1,
        limit_test_samples=1,
    )

    assert [row.proxy_group for row in selected] == ["a_class/S0001__v0__defect0"]
