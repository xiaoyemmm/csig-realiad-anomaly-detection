from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import csig_resize_cache as resize_cache


def _write_image(path: Path, shape: tuple[int, int] = (31, 47), value: int = 80) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((shape[0], shape[1], 3), value, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def test_resolve_split_root_accepts_nested_and_flat_layouts(tmp_path: Path) -> None:
    nested = tmp_path / "data" / "extracted" / "Train" / "Train"
    flat = tmp_path / "old" / "data" / "extracted" / "Train"
    _write_image(nested / "class_a" / "S0001" / "0.png")
    _write_image(flat / "class_b" / "S0001" / "0.png")

    assert resize_cache.resolve_split_root(tmp_path / "data" / "extracted", "Train") == nested
    assert resize_cache.resolve_split_root(tmp_path / "old" / "data" / "extracted", "Train") == flat


def test_build_cache_preserves_layout_and_skips_existing_files(tmp_path: Path) -> None:
    extracted = tmp_path / "data" / "extracted"
    for split in ["Train", "Test_A"]:
        for view in range(2):
            _write_image(extracted / split / split / "class_a" / "S0001" / f"{view}.png", value=40 + view)

    output = tmp_path / "cache_512_jpg" / "extracted"
    summary_first = resize_cache.build_cache(
        extracted_root=extracted,
        output_extracted_root=output,
        size=16,
        workers=1,
        splits=("Train", "Test_A"),
    )
    summary_second = resize_cache.build_cache(
        extracted_root=extracted,
        output_extracted_root=output,
        size=16,
        workers=1,
        splits=("Train", "Test_A"),
    )

    cached = output / "Train" / "Train" / "class_a" / "S0001" / "0.png"
    img = cv2.imread(str(cached), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (16, 16)
    assert summary_first.total == 4
    assert summary_first.written == 4
    assert summary_second.total == 4
    assert summary_second.written == 0
    assert (output / "Test_A" / "Test_A" / "class_a" / "S0001" / "1.png").exists()
