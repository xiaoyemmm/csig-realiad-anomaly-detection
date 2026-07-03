"""Soft-gate mask post-processing for CSIG submission.

Applies a sigmoid-shaped weight to each group's masks based on its anomaly_score.
Groups with low scores (likely normal) get dimmed; high-score groups stay unchanged.
Unlike binary lowgate, the continuous weighting preserves P-AUROC while improving P-AP.

Usage:
    python code/soft_gate_masks.py \
      --source submissions/submission_FINAL_BEST_old99_lowgate001.zip \
      --output-dir outputs/soft_gate_p25 \
      --zip-path submissions/submission_softgate_p25.zip \
      --zero-below 0.10 \
      --full-above 0.35 \
      --gamma 1.0
"""
from __future__ import annotations

import argparse
import csv
import math
import shutil
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

IMAGE_SIZE = (448, 448)
VIEWS = range(5)


def _extract_if_zip(path: Path, work_dir: Path) -> Path:
    if path.suffix.lower() != ".zip":
        return path
    out = work_dir / "source"
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as zf:
        zf.extractall(out)
    return out


def read_scores(source_root: Path) -> dict[str, float]:
    with (source_root / "submission.csv").open("r", encoding="utf-8-sig") as f:
        return {r["group_folder"]: float(r["anomaly_score"]) for r in csv.DictReader(f)}


def gate_weight(score: float, zero_below: float, full_above: float, gamma: float) -> float:
    """Sigmoid-style continuous weight: 0 at zero_below, 1 at full_above."""
    if score <= zero_below:
        return 0.0
    if score >= full_above:
        return 1.0
    # Linear ramp, then gamma
    t = (score - zero_below) / max(full_above - zero_below, 1e-6)
    return float(t ** gamma)


def apply_gate(source_root: Path, output_dir: Path, zip_path: Path,
               zero_below: float, full_above: float, gamma: float) -> Path:
    scores = read_scores(source_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_root / "submission.csv", output_dir / "submission.csv")

    masks_src = source_root / "predicted_masks"
    masks_dst = output_dir / "predicted_masks"
    if masks_dst.exists():
        shutil.rmtree(masks_dst)
    masks_dst.mkdir(parents=True, exist_ok=True)

    zeroed = kept = 0
    for group, score in scores.items():
        cls, sample = group.split("/", 1)
        src_sample = masks_src / cls / sample
        dst_sample = masks_dst / cls / sample
        dst_sample.mkdir(parents=True, exist_ok=True)

        w = gate_weight(score, zero_below, full_above, gamma)
        for view in VIEWS:
            src_path = src_sample / f"{view}_mask.png"
            dst_path = dst_sample / f"{view}_mask.png"
            if not src_path.exists():
                cv2.imwrite(str(dst_path), np.zeros(IMAGE_SIZE, dtype=np.uint8))
                continue
            mask = cv2.imread(str(src_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                cv2.imwrite(str(dst_path), np.zeros(IMAGE_SIZE, dtype=np.uint8))
                continue
            if w == 0.0:
                out = np.zeros(IMAGE_SIZE, dtype=np.uint8)
                zeroed += 1
            elif w == 1.0:
                out = mask
                kept += 1
            else:
                out = np.clip(mask.astype(np.float32) * w, 0, 255).astype(np.uint8)
                kept += 1
            cv2.imwrite(str(dst_path), out)

    # Pack zip
    if zip_path.exists():
        zip_path.unlink()
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(output_dir / "submission.csv", "submission.csv")
        for p in sorted(masks_dst.rglob("*_mask.png")):
            z.write(p, p.relative_to(output_dir).as_posix())
    print(f"zeroed_masks={zeroed} kept_masks={kept} zip={zip_path}")
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--zip-path", type=Path, required=True)
    parser.add_argument("--zero-below", type=float, default=0.10,
                        help="scores below this get zero mask")
    parser.add_argument("--full-above", type=float, default=0.35,
                        help="scores above this keep full mask")
    parser.add_argument("--gamma", type=float, default=1.0,
                        help="ramp shape: 1.0=linear, 2.0=convex")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as td:
        src = _extract_if_zip(args.source, Path(td))
        apply_gate(src, args.output_dir, args.zip_path,
                   args.zero_below, args.full_above, args.gamma)


if __name__ == "__main__":
    main()
