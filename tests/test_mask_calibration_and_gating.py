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

import calibrate_submission_masks as calibrate
import consensus_mask_gating as consensus


def _write_output(root: Path, group: str = "class_a/S0001") -> None:
    cls, sample = group.split("/", 1)
    mask_dir = root / "predicted_masks" / cls / sample
    mask_dir.mkdir(parents=True, exist_ok=True)
    with (root / "submission.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group_folder", "anomaly_score"])
        writer.writerow([group, 0.9])
    for view in range(5):
        img = np.zeros((448, 448), dtype=np.uint8)
        img[10:20, 10:20] = 20 + view
        cv2.imwrite(str(mask_dir / f"{view}_mask.png"), img)


def test_class_view_global_calibration_keeps_low_masks_dark(tmp_path: Path) -> None:
    src = tmp_path / "src"
    _write_output(src, "class_a/S0001")
    _write_output(src, "class_a/S0002")
    high = np.zeros((448, 448), dtype=np.uint8)
    high[100:180, 100:180] = 240
    cv2.imwrite(str(src / "predicted_masks/class_a/S0002/0_mask.png"), high)

    out = tmp_path / "out"
    calibrate.calibrate_submission_masks(
        source_root=src,
        output_dir=out,
        zip_path=tmp_path / "cal.zip",
        lo_pct=50.0,
        hi_pct=99.9,
        gamma=1.0,
    )

    low_mask = cv2.imread(str(out / "predicted_masks/class_a/S0001/0_mask.png"), cv2.IMREAD_GRAYSCALE)
    high_mask = cv2.imread(str(out / "predicted_masks/class_a/S0002/0_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert int(low_mask.max()) < 40
    assert int(high_mask.max()) == 255


def test_consensus_gating_keeps_only_high_agreement_regions(tmp_path: Path) -> None:
    base = tmp_path / "base"
    gate = tmp_path / "gate"
    _write_output(base)
    _write_output(gate)
    base_img = np.zeros((448, 448), dtype=np.uint8)
    gate_img = np.zeros((448, 448), dtype=np.uint8)
    base_img[50:100, 50:100] = 220
    base_img[250:300, 250:300] = 210
    gate_img[50:100, 50:100] = 230
    cv2.imwrite(str(base / "predicted_masks/class_a/S0001/0_mask.png"), base_img)
    cv2.imwrite(str(gate / "predicted_masks/class_a/S0001/0_mask.png"), gate_img)

    out = tmp_path / "out"
    consensus.consensus_gate_submission(
        base_root=base,
        gate_roots=[gate],
        output_dir=out,
        zip_path=tmp_path / "consensus.zip",
        base_threshold=0.5,
        gate_threshold=0.5,
        dilate_kernel=0,
    )

    mask = cv2.imread(str(out / "predicted_masks/class_a/S0001/0_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert int(mask[70, 70]) >= 200
    assert int(mask[270, 270]) == 0
    with zipfile.ZipFile(tmp_path / "consensus.zip") as zf:
        assert zf.testzip() is None
