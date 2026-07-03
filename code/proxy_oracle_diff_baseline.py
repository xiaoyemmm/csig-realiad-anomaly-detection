from __future__ import annotations

import argparse
import csv
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np


def load_color(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    if size is not None and img.shape[:2] != size:
        img = cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    return img


def normalize_map(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.percentile(arr, 1.0))
    hi = float(np.percentile(arr, 99.5))
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)


def build_diff_predictions(dataset_root: Path, output_root: Path, manifest: Path | None = None, overwrite: bool = True) -> int:
    manifest = manifest or (dataset_root / "manifest.csv")
    if not manifest.exists():
        raise FileNotFoundError(manifest)
    if overwrite and output_root.exists():
        shutil.rmtree(output_root)
    masks_root = output_root / "predicted_masks"
    masks_root.mkdir(parents=True, exist_ok=True)

    count = 0
    with manifest.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            image_path = dataset_root / "images" / row["image"]
            reference_path = dataset_root / "images" / row.get("reference_image", row["image"])
            out_rel = Path(row.get("prediction_mask") or row["mask"])
            image = load_color(image_path)
            reference = load_color(reference_path, size=image.shape[:2])
            diff = cv2.absdiff(image, reference).astype(np.float32).mean(axis=2)
            diff = cv2.GaussianBlur(diff, (0, 0), sigmaX=1.0, sigmaY=1.0)
            out_path = masks_root / out_rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), normalize_map(diff))
            count += 1
    return count


def make_zip(output_root: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for mask_path in sorted((output_root / "predicted_masks").rglob("*.png")):
            z.write(mask_path, mask_path.relative_to(output_root).as_posix())


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate aligned oracle-diff masks for proxy evaluator sanity checks.")
    parser.add_argument("--dataset-root", type=Path, default=Path("outputs/proxy_zero_shot/pseudo_dataset"))
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/proxy_zero_shot/oracle_diff"))
    parser.add_argument("--zip-path", type=Path, default=None)
    parser.add_argument("--keep-existing", action="store_true")
    args = parser.parse_args()

    count = build_diff_predictions(args.dataset_root, args.output_root, manifest=args.manifest, overwrite=not args.keep_existing)
    print(f"wrote {count} masks to {args.output_root / 'predicted_masks'}")
    if args.zip_path is not None:
        make_zip(args.output_root, args.zip_path)
        print(args.zip_path)


if __name__ == "__main__":
    main()
