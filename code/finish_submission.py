from __future__ import annotations

import csv
import zipfile
from pathlib import Path

import cv2
import numpy as np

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


def main() -> None:
    base = Path("D:/tianchi_csig_iad")
    train_root = base / "data/extracted/Train/Train"
    test_root = base / "data/extracted/Test_A/Test_A"
    out = base / "outputs/statistical_baseline"
    template_dir = out / "templates"
    masks_root = out / "predicted_masks"
    out.mkdir(parents=True, exist_ok=True)
    template_dir.mkdir(parents=True, exist_ok=True)
    masks_root.mkdir(parents=True, exist_ok=True)

    rows: list[tuple[str, float]] = []
    for class_dir in sorted(p for p in test_root.iterdir() if p.is_dir()):
        for sample_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            view_scores = []
            out_sample = masks_root / class_dir.name / sample_dir.name
            out_sample.mkdir(parents=True, exist_ok=True)
            for view in VIEWS:
                mask_path = out_sample / f"{view}_mask.png"
                template_path = template_dir / f"{class_dir.name}__{view}.png"
                img_path = sample_dir / f"{view}.png"
                score = 0.0
                if img_path.exists() and template_path.exists():
                    img = read_gray(img_path)
                    tmpl = read_gray(template_path)
                    diff = np.abs(img - tmpl)
                    score = float(np.percentile(diff, 99) / 255.0)
                    if not mask_path.exists():
                        cv2.imwrite(str(mask_path), robust_norm(diff))
                elif not mask_path.exists():
                    cv2.imwrite(str(mask_path), np.zeros(IMAGE_SIZE, dtype=np.uint8))
                view_scores.append(score)
            score = float(np.mean(sorted(view_scores)[-2:])) if len(view_scores) >= 2 else float(np.mean(view_scores))
            rows.append((f"{class_dir.name}/{sample_dir.name}", score))

    csv_path = out / "submission.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["group_folder", "anomaly_score"])
        writer.writerows(rows)

    expected = len(rows)
    mask_count = len(list(masks_root.rglob("*_mask.png")))
    if expected != 750:
        raise RuntimeError(f"expected 750 samples, got {expected}")
    if mask_count != expected * 5:
        raise RuntimeError(f"expected {expected*5} masks, got {mask_count}")

    zip_path = base / "submissions/submission_statistical_baseline.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(csv_path, "submission.csv")
        for mask_path in sorted(masks_root.rglob("*_mask.png")):
            z.write(mask_path, mask_path.relative_to(out).as_posix())

    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        assert "submission.csv" in names
        assert len([n for n in names if n.startswith("predicted_masks/") and n.endswith("_mask.png")]) == 3750
    print(zip_path)
    print(f"samples={expected} masks={mask_count} size={zip_path.stat().st_size}")


if __name__ == "__main__":
    main()
