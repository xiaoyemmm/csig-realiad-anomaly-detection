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

import candidate_grid_selftest as cg


def _write_mask(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((448, 448), value, dtype=np.uint8))


def _write_submission(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with (root / "submission.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group_folder", "anomaly_score"])
        writer.writerow(["class_a/S0001", "0.005"])
        writer.writerow(["class_a/S0002", "0.500"])
    for sample, value in [("S0001", 50), ("S0002", 120)]:
        for view in range(5):
            _write_mask(root / "predicted_masks" / "class_a" / sample / f"{view}_mask.png", value + view)


def test_low_score_gate_preserves_csv_and_only_zeroes_low_score_groups(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _write_submission(source)
    zip_path = tmp_path / "lowgate.zip"

    stats = cg.build_low_score_gate_candidate(source, tmp_path / "out", zip_path, score_threshold=0.01)

    assert stats.low_groups == 1
    assert stats.zeroed_masks == 5
    assert stats.copied_masks == 5
    assert (tmp_path / "out" / "submission.csv").read_bytes() == (source / "submission.csv").read_bytes()
    assert cv2.imread(str(tmp_path / "out/predicted_masks/class_a/S0001/0_mask.png"), cv2.IMREAD_GRAYSCALE).max() == 0
    assert cv2.imread(str(tmp_path / "out/predicted_masks/class_a/S0002/0_mask.png"), cv2.IMREAD_GRAYSCALE).max() == 120
    with zipfile.ZipFile(zip_path) as zf:
        assert zf.testzip() is None
        assert len([n for n in zf.namelist() if n.endswith("_mask.png")]) == 10


def test_selftest_rows_include_calibrated_estimate_and_risk(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _write_submission(source)
    zip_path = tmp_path / "candidate.zip"
    cg.make_zip(source, zip_path)

    baseline = cg.analyze_submission(zip_path, baseline_csv_sha=None)
    row = cg.score_selftest_row(
        candidate=baseline,
        baseline=baseline,
        known_baseline_score=74.3858,
        known_lowgate_score=74.4471,
        known_lowgate_zeroed_groups=6,
    )

    assert row["official_score"] == ""
    assert float(row["selftest_estimate"]) == 74.3858
    assert row["risk_level"] == "low"
    assert row["csv_matches_baseline"] == "yes"
