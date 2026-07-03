from __future__ import annotations

import argparse
import csv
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
    scores: dict[str, float] = {}
    with (source_root / "submission.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            scores[row["group_folder"]] = float(row["anomaly_score"])
    return scores


def read_mask(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    if img.shape != IMAGE_SIZE:
        img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0


def robust01(arr: np.ndarray, lo_pct: float = 0.0, hi_pct: float = 100.0) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.percentile(arr, [lo_pct, hi_pct])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def remove_small_components(mask01: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 0:
        return mask01
    binary = (mask01 > 0).astype(np.uint8)
    n_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = np.zeros_like(binary)
    for label in range(1, n_labels):
        if int(stats[label, cv2.CC_STAT_AREA]) >= min_area:
            keep[labels == label] = 1
    return mask01 * keep.astype(np.float32)


def postprocess_mask(
    mask01: np.ndarray,
    min_component_area: int,
    open_kernel: int,
    close_kernel: int,
    blur_sigma: float,
    gamma: float,
) -> np.ndarray:
    arr = np.nan_to_num(mask01.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 1.0)
    arr = np.power(arr, max(gamma, 1e-6))
    if open_kernel > 1:
        kernel = np.ones((open_kernel, open_kernel), dtype=np.uint8)
        arr = cv2.morphologyEx(arr, cv2.MORPH_OPEN, kernel)
    if close_kernel > 1:
        kernel = np.ones((close_kernel, close_kernel), dtype=np.uint8)
        arr = cv2.morphologyEx(arr, cv2.MORPH_CLOSE, kernel)
    arr = remove_small_components(arr, min_component_area)
    if blur_sigma > 0:
        arr = cv2.GaussianBlur(arr, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def make_zip(output_dir: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        zf.write(output_dir / "submission.csv", "submission.csv")
        for mask_path in sorted((output_dir / "predicted_masks").rglob("*_mask.png")):
            zf.write(mask_path, mask_path.relative_to(output_dir).as_posix())


def postprocess_submission(
    source_root: Path,
    output_dir: Path,
    zip_path: Path,
    score_gate: float,
    view_gate_ratio: float,
    min_component_area: int,
    open_kernel: int,
    close_kernel: int,
    blur_sigma: float,
    gamma: float,
) -> Path:
    if not (source_root / "submission.csv").exists():
        raise FileNotFoundError(source_root / "submission.csv")
    if not (source_root / "predicted_masks").exists():
        raise FileNotFoundError(source_root / "predicted_masks")

    output_dir.mkdir(parents=True, exist_ok=True)
    masks_out = output_dir / "predicted_masks"
    if masks_out.exists():
        shutil.rmtree(masks_out)
    masks_out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_root / "submission.csv", output_dir / "submission.csv")

    scores = read_scores(source_root)
    for group, score in sorted(scores.items()):
        cls, sample = group.split("/", 1)
        src_sample = source_root / "predicted_masks" / cls / sample
        out_sample = masks_out / cls / sample
        out_sample.mkdir(parents=True, exist_ok=True)
        masks = {view: read_mask(src_sample / f"{view}_mask.png") for view in VIEWS}
        peaks = {view: float(mask.max()) for view, mask in masks.items()}
        group_peak = max(peaks.values()) if peaks else 0.0
        threshold = group_peak * max(0.0, min(1.0, view_gate_ratio))

        for view in VIEWS:
            if score <= score_gate or peaks[view] < threshold or group_peak <= 0:
                out = np.zeros(IMAGE_SIZE, dtype=np.uint8)
            else:
                processed = postprocess_mask(
                    masks[view],
                    min_component_area=min_component_area,
                    open_kernel=open_kernel,
                    close_kernel=close_kernel,
                    blur_sigma=blur_sigma,
                    gamma=gamma,
                )
                out = np.clip(processed * 255.0, 0, 255).astype(np.uint8)
            cv2.imwrite(str(out_sample / f"{view}_mask.png"), out)

    make_zip(output_dir, zip_path)
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply score gate, view gate, and morphology to CSIG masks.")
    parser.add_argument("--source", type=Path, required=True, help="candidate output dir or zip")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--zip-path", type=Path, required=True)
    parser.add_argument("--score-gate", type=float, default=0.0)
    parser.add_argument("--view-gate-ratio", type=float, default=0.35)
    parser.add_argument("--min-component-area", type=int, default=4)
    parser.add_argument("--open-kernel", type=int, default=0)
    parser.add_argument("--close-kernel", type=int, default=3)
    parser.add_argument("--blur-sigma", type=float, default=0.4)
    parser.add_argument("--gamma", type=float, default=0.85)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as td:
        source_root = _extract_if_zip(args.source, Path(td))
        zip_path = postprocess_submission(
            source_root=source_root,
            output_dir=args.output_dir,
            zip_path=args.zip_path,
            score_gate=args.score_gate,
            view_gate_ratio=args.view_gate_ratio,
            min_component_area=args.min_component_area,
            open_kernel=args.open_kernel,
            close_kernel=args.close_kernel,
            blur_sigma=args.blur_sigma,
            gamma=args.gamma,
        )
    print(zip_path)


if __name__ == "__main__":
    main()
