from __future__ import annotations

import argparse
import csv
import math
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np

EXPECTED_VIEWS = range(5)
IMAGE_SIZE = (448, 448)


def read_scores(output_dir: Path) -> dict[str, float]:
    csv_path = output_dir / "submission.csv"
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    scores: dict[str, float] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            scores[row["group_folder"]] = float(row["anomaly_score"])
    return scores


def rank_normalize(scores: dict[str, float]) -> dict[str, float]:
    items = sorted(scores.items(), key=lambda kv: kv[1])
    if len(items) <= 1:
        return {k: 0.0 for k in scores}
    out: dict[str, float] = {}
    for rank, (key, _value) in enumerate(items):
        out[key] = rank / (len(items) - 1)
    return out


def robust_mask_norm(mask: np.ndarray) -> np.ndarray:
    mask = np.nan_to_num(mask.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.percentile(mask, [1, 99.5])
    if hi <= lo:
        return np.zeros_like(mask, dtype=np.float32)
    return np.clip((mask - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def load_mask(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return np.zeros(IMAGE_SIZE, dtype=np.float32)
    if img.shape != IMAGE_SIZE:
        img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return robust_mask_norm(img)


def blend_masks(output_dirs: list[Path], weights: list[float], group: str, view: int) -> np.ndarray:
    acc = np.zeros(IMAGE_SIZE, dtype=np.float32)
    total = 0.0
    cls, sample = group.split("/", 1)
    rel = Path("predicted_masks") / cls / sample / f"{view}_mask.png"
    for output_dir, weight in zip(output_dirs, weights):
        mask_path = output_dir / rel
        if mask_path.exists():
            acc += weight * load_mask(mask_path)
            total += weight
    if total <= 0:
        return np.zeros(IMAGE_SIZE, dtype=np.uint8)
    acc /= total
    acc = cv2.GaussianBlur(acc, (0, 0), sigmaX=1.2, sigmaY=1.2)
    return np.clip(acc * 255, 0, 255).astype(np.uint8)


def parse_weights(text: str | None, count: int) -> list[float]:
    if not text:
        return [1.0 / count] * count
    weights = [float(x) for x in text.split(",")]
    if len(weights) != count:
        raise ValueError(f"weights count {len(weights)} != outputs count {count}")
    total = sum(weights)
    if total <= 0:
        raise ValueError("weights sum must be positive")
    return [w / total for w in weights]


def make_zip(output_dir: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(output_dir / "submission.csv", "submission.csv")
        for mask_path in sorted((output_dir / "predicted_masks").rglob("*_mask.png")):
            z.write(mask_path, mask_path.relative_to(output_dir).as_posix())


def ensemble(output_dirs: list[Path], output_dir: Path, zip_path: Path, weights: list[float]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    masks_root = output_dir / "predicted_masks"
    if masks_root.exists():
        shutil.rmtree(masks_root)
    masks_root.mkdir(parents=True, exist_ok=True)

    raw_scores = [read_scores(d) for d in output_dirs]
    normalized = [rank_normalize(s) for s in raw_scores]
    groups = sorted(set.intersection(*(set(s) for s in normalized)))
    if not groups:
        raise RuntimeError("no common groups across candidate submissions")

    rows: list[tuple[str, float]] = []
    for group in groups:
        score = sum(weight * normalized_scores[group] for weight, normalized_scores in zip(weights, normalized))
        score = min(max(score, 0.0), 1.0)
        if not math.isfinite(score):
            score = 0.0
        rows.append((group, score))
        cls, sample = group.split("/", 1)
        out_sample = masks_root / cls / sample
        out_sample.mkdir(parents=True, exist_ok=True)
        for view in EXPECTED_VIEWS:
            mask = blend_masks(output_dirs, weights, group, view)
            cv2.imwrite(str(out_sample / f"{view}_mask.png"), mask)

    csv_path = output_dir / "submission.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group_folder", "anomaly_score"])
        writer.writerows(rows)

    make_zip(output_dir, zip_path)
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Blend multiple CSIG IAD candidate output directories.")
    parser.add_argument("--outputs", nargs="+", required=True, type=Path, help="candidate dirs containing submission.csv and predicted_masks/")
    parser.add_argument("--weights", default=None, help="comma-separated weights, default equal")
    parser.add_argument("--output-dir", type=Path, default=Path("D:/tianchi_csig_iad/outputs/ensemble"))
    parser.add_argument("--zip-path", type=Path, default=Path("D:/tianchi_csig_iad/submissions/submission_ensemble.zip"))
    args = parser.parse_args()

    weights = parse_weights(args.weights, len(args.outputs))
    zip_path = ensemble(args.outputs, args.output_dir, args.zip_path, weights)
    print(zip_path)
    print(f"candidates={len(args.outputs)} weights={weights}")


if __name__ == "__main__":
    main()
