from __future__ import annotations

import argparse
import csv
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

IMAGE_SIZE = (448, 448)
VIEWS = range(5)


def read_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    if img.shape != IMAGE_SIZE:
        img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return img.astype(np.float32)


def robust_norm(arr: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(arr, [2, 98])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.uint8)
    out = np.clip((arr - lo) / (hi - lo), 0, 1)
    return (out * 255).astype(np.uint8)


def build_templates(train_root: Path, cache_dir: Path) -> dict[str, list[np.ndarray]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    templates: dict[str, list[np.ndarray]] = {}
    class_dirs = sorted(p for p in train_root.iterdir() if p.is_dir())
    for class_dir in tqdm(class_dirs, desc="build templates"):
        sample_dirs = sorted(p for p in class_dir.iterdir() if p.is_dir())
        class_templates = []
        for view in VIEWS:
            imgs = [read_gray(sample / f"{view}.png") for sample in sample_dirs if (sample / f"{view}.png").exists()]
            if not imgs:
                raise RuntimeError(f"no images for {class_dir.name} view {view}")
            median = np.median(np.stack(imgs, axis=0), axis=0).astype(np.float32)
            class_templates.append(median)
            cv2.imwrite(str(cache_dir / f"{class_dir.name}__{view}.png"), median.astype(np.uint8))
        templates[class_dir.name] = class_templates
    return templates


def generate_submission(train_root: Path, test_root: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    masks_root = output_dir / "predicted_masks"
    masks_root.mkdir(parents=True, exist_ok=True)
    templates = build_templates(train_root, output_dir / "templates")
    rows: list[tuple[str, float]] = []
    score_debug = []

    class_dirs = sorted(p for p in test_root.iterdir() if p.is_dir())
    for class_dir in tqdm(class_dirs, desc="predict"):
        if class_dir.name not in templates:
            continue
        for sample_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            view_scores = []
            out_sample = masks_root / class_dir.name / sample_dir.name
            out_sample.mkdir(parents=True, exist_ok=True)
            for view in VIEWS:
                img_path = sample_dir / f"{view}.png"
                if not img_path.exists():
                    mask = np.zeros(IMAGE_SIZE, dtype=np.uint8)
                    view_scores.append(0.0)
                else:
                    img = read_gray(img_path)
                    diff = np.abs(img - templates[class_dir.name][view])
                    mask = robust_norm(diff)
                    # Use high-percentile residual to reduce background noise.
                    view_scores.append(float(np.percentile(diff, 99) / 255.0))
                cv2.imwrite(str(out_sample / f"{view}_mask.png"), mask)
            group_folder = f"{class_dir.name}/{sample_dir.name}"
            score = float(np.mean(sorted(view_scores)[-2:])) if len(view_scores) >= 2 else float(np.mean(view_scores))
            rows.append((group_folder, score))
            score_debug.append({"group_folder": group_folder, "score": score, "view_scores": view_scores})

    csv_path = output_dir / "submission.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["group_folder", "anomaly_score"])
        writer.writerows(rows)
    (output_dir / "score_debug.json").write_text(json.dumps(score_debug[:50], indent=2), encoding="utf-8")

    zip_path = output_dir.parent / "submission_statistical_baseline.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(csv_path, "submission.csv")
        for mask_path in masks_root.rglob("*.png"):
            z.write(mask_path, mask_path.relative_to(output_dir).as_posix())
    return zip_path


def validate_submission(zip_path: Path, expected_samples: int) -> None:
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        if "submission.csv" not in names:
            raise RuntimeError("submission.csv missing")
        mask_names = [n for n in names if n.startswith("predicted_masks/") and n.endswith("_mask.png")]
        if len(mask_names) != expected_samples * 5:
            raise RuntimeError(f"mask count mismatch: {len(mask_names)} != {expected_samples * 5}")
        with z.open("submission.csv") as f:
            rows = f.read().decode("utf-8").strip().splitlines()
        if len(rows) != expected_samples + 1:
            raise RuntimeError(f"csv rows mismatch: {len(rows)} != {expected_samples + 1}")
    print(f"validated {zip_path} samples={expected_samples} masks={expected_samples*5}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-root", type=Path, default=Path("data/extracted/Train/Train"))
    parser.add_argument("--test-root", type=Path, default=Path("data/extracted/Test_A/Test_A"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/statistical_baseline"))
    args = parser.parse_args()
    expected_samples = sum(1 for c in args.test_root.iterdir() if c.is_dir() for s in c.iterdir() if s.is_dir())
    zip_path = generate_submission(args.train_root, args.test_root, args.output_dir)
    validate_submission(zip_path, expected_samples)
    print(zip_path)


if __name__ == "__main__":
    main()
