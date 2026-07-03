from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import inpformer_spatial_baseline as spatial


def test_spatial_baseline_suppresses_fixed_normal_residual_and_keeps_defect() -> None:
    base = np.zeros((8, 8), dtype=np.float32)
    base[:, :2] = 0.10
    base[3:5, :] += 0.05

    normal_maps = [base + 0.002 * i for i in range(4)]
    defect = base.copy()
    defect[5:7, 5:7] += 0.20

    baseline, mad = spatial.compute_spatial_baseline(normal_maps, blur_sigma=0.0)
    normal_residual = spatial.subtract_spatial_baseline(normal_maps[0], baseline, mad, mad_alpha=1.0)
    defect_residual = spatial.subtract_spatial_baseline(defect, baseline, mad, mad_alpha=1.0)

    assert float(normal_residual.max()) < 0.01
    assert float(defect_residual[5:7, 5:7].mean()) > 0.15


def test_soft_gate_dims_low_score_and_keeps_high_score() -> None:
    assert spatial.gate_weight(0.05, zero_below=0.10, full_above=0.35, gamma=1.0) == 0.0
    assert spatial.gate_weight(0.40, zero_below=0.10, full_above=0.35, gamma=1.0) == 1.0
    mid = spatial.gate_weight(0.225, zero_below=0.10, full_above=0.35, gamma=2.0)
    assert 0.20 < mid < 0.30
