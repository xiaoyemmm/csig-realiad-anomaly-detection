from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def normal_half_percentiles(
    chunks: Sequence[np.ndarray],
    lo_pct: float,
    hi_pct: float,
    min_values: int = 10,
) -> tuple[float, float]:
    arrays = [np.asarray(chunk, dtype=np.float32).reshape(-1) for chunk in chunks]
    vals = np.concatenate(arrays)
    if not arrays:
        return 0.0, 0.0

    image_maxes = np.array([float(arr.max()) if arr.size else 0.0 for arr in arrays], dtype=np.float32)
    normal_threshold = float(np.percentile(image_maxes, 50.0))
    normal_arrays = [arr for arr, mx in zip(arrays, image_maxes) if mx <= normal_threshold]
    normal_vals = np.concatenate(normal_arrays) if normal_arrays else vals
    if normal_vals.size <= min_values:
        normal_vals = vals
    return float(np.percentile(normal_vals, lo_pct)), float(np.percentile(normal_vals, hi_pct))
