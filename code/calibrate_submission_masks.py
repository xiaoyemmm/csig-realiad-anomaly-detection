from __future__ import annotations

import argparse
import csv
import shutil
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

IMAGE_SIZE = (448, 448)


def extract_if_zip(path: Path, work_dir: Path) -> Path:
    if path.suffix.lower() != ".zip":
        return path
    out = work_dir / "source"
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as zf:
        zf.extractall(out)
    return out


def read_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    if img.shape != IMAGE_SIZE:
        img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return img.astype(np.float32)


def make_zip(output_dir: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        zf.write(output_dir / "submission.csv", "submission.csv")
        for mask_path in sorted((output_dir / "predicted_masks").rglob("*_mask.png")):
            zf.write(mask_path, mask_path.relative_to(output_dir).as_posix())


def _class_view_key(mask_path: Path, masks_root: Path) -> tuple[str, int]:
    rel = mask_path.relative_to(masks_root)
    cls = rel.parts[0]
    view = int(Path(rel.parts[-1]).stem.replace("_mask", ""))
    return cls, view


def calibrate_submission_masks(
    source_root: Path,
    output_dir: Path,
    zip_path: Path,
    lo_pct: float,
    hi_pct: float,
    gamma: float,
) -> Path:
    masks_root = source_root / "predicted_masks"
    if not masks_root.exists():
        raise FileNotFoundError(masks_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_masks = output_dir / "predicted_masks"
    if out_masks.exists():
        shutil.rmtree(out_masks)
    out_masks.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_root / "submission.csv", output_dir / "submission.csv")

    masks = sorted(masks_root.rglob("*_mask.png"))
    pools: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
    for mask_path in masks:
        key = _class_view_key(mask_path, masks_root)
        pools[key].append(read_gray(mask_path).reshape(-1)[::37])
    scales: dict[tuple[str, int], tuple[float, float]] = {}
    for key, chunks in pools.items():
        vals = np.concatenate(chunks)
        lo, hi = np.percentile(vals, [lo_pct, hi_pct])
        scales[key] = (float(lo), float(hi))

    for mask_path in masks:
        key = _class_view_key(mask_path, masks_root)
        lo, hi = scales[key]
        arr = read_gray(mask_path)
        denom = max(hi - lo, 1e-6)
        norm = np.clip((arr - lo) / denom, 0.0, 1.0)
        norm = np.power(norm, max(gamma, 1e-6))
        rel = mask_path.relative_to(masks_root)
        out_path = out_masks / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), np.clip(norm * 255.0, 0, 255).astype(np.uint8))

    make_zip(output_dir, zip_path)
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate CSIG masks with fixed per-class/view percentiles.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--zip-path", type=Path, required=True)
    parser.add_argument("--lo-pct", type=float, default=50.0)
    parser.add_argument("--hi-pct", type=float, default=99.5)
    parser.add_argument("--gamma", type=float, default=1.0)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as td:
        source = extract_if_zip(args.source, Path(td))
        zip_path = calibrate_submission_masks(
            source,
            args.output_dir,
            args.zip_path,
            lo_pct=args.lo_pct,
            hi_pct=args.hi_pct,
            gamma=args.gamma,
        )
    print(zip_path)


if __name__ == "__main__":
    main()
