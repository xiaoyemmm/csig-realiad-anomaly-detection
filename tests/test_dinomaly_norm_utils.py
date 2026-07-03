from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DINOMALY = ROOT / "code" / "dinomaly"
if str(DINOMALY) not in sys.path:
    sys.path.insert(0, str(DINOMALY))

import csig_norm_utils as norm_utils


def test_normal_half_percentiles_ignore_anomalous_high_maps() -> None:
    normal_a = np.full((4, 4), 0.10, dtype=np.float32)
    normal_b = np.full((4, 4), 0.20, dtype=np.float32)
    anomaly = np.full((4, 4), 10.0, dtype=np.float32)

    lo, hi = norm_utils.normal_half_percentiles(
        [normal_a, normal_b, anomaly],
        lo_pct=0.0,
        hi_pct=100.0,
    )

    assert np.isclose(lo, 0.10)
    assert np.isclose(hi, 0.20)


def test_normal_half_percentiles_falls_back_when_pool_is_too_small() -> None:
    one_pixel = np.array([0.5], dtype=np.float32)

    lo, hi = norm_utils.normal_half_percentiles(
        [one_pixel],
        lo_pct=0.0,
        hi_pct=100.0,
        min_values=10,
    )

    assert np.isclose(lo, 0.5)
    assert np.isclose(hi, 0.5)
