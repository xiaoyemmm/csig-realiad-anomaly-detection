from __future__ import annotations

import argparse
import csv
import math
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score)
    y_true = y_true[order].astype(np.float64)
    positives = float(y_true.sum())
    if positives <= 0:
        return float("nan")
    tp = np.cumsum(y_true)
    precision = tp / (np.arange(len(y_true)) + 1)
    return float((precision * y_true).sum() / positives)


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = y_true.astype(np.uint8)
    pos = int(y_true.sum())
    neg = int(len(y_true) - pos)
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)
    pos_ranks = ranks[y_true == 1].sum()
    return float((pos_ranks - pos * (pos + 1) / 2) / (pos * neg))


def f1_max(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-y_score)
    y_true = y_true[order].astype(np.float64)
    positives = float(y_true.sum())
    if positives <= 0:
        return float("nan")
    tp = np.cumsum(y_true)
    fp = np.cumsum(1.0 - y_true)
    fn = positives - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(np.max(f1))


def load_gray(path: Path, size: int = 448) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    if img.shape != (size, size):
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0


def resolve_prediction_root(path: Path, tmp_root: Path) -> Path:
    if path.suffix.lower() == ".zip":
        out = tmp_root / path.stem
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path) as z:
            z.extractall(out)
        return out
    if (path / "predicted_masks").exists():
        return path
    return path.parent if path.name == "predicted_masks" else path


def prediction_path(root: Path, row: dict[str, str], allow_legacy_view_paths: bool = False) -> Path | None:
    prediction_mask = row.get("prediction_mask") or row.get("mask")
    candidates: list[Path] = []
    if prediction_mask:
        rel_path = Path(prediction_mask)
        candidates.extend(
            [
                root / "predicted_masks" / rel_path,
                root / rel_path,
            ]
        )

    if allow_legacy_view_paths:
        class_name = row["class_name"]
        sample_id = row["sample_id"]
        view = int(row["view"])
        candidates.extend(
            [
                root / "predicted_masks" / class_name / sample_id / f"{view}_mask.png",
                root / class_name / sample_id / f"{view}_mask.png",
                root / class_name / sample_id / f"{view}.png",
            ]
        )

    for path in candidates:
        if path.exists():
            return path
    return None


def evaluate_candidate(
    manifest_rows: list[dict[str, str]],
    dataset_root: Path,
    pred_root: Path,
    max_pixels: int,
    seed: int,
    allow_legacy_view_paths: bool = False,
) -> dict[str, float | int | str]:
    rng = np.random.default_rng(seed)
    pixel_true_chunks: list[np.ndarray] = []
    pixel_score_chunks: list[np.ndarray] = []
    image_true: list[int] = []
    image_score: list[float] = []
    missing = 0

    for row in manifest_rows:
        gt = load_gray(dataset_root / "masks" / row["mask"])
        pred_path = prediction_path(pred_root, row, allow_legacy_view_paths=allow_legacy_view_paths)
        if pred_path is None:
            pred = np.zeros_like(gt)
            missing += 1
        else:
            pred = load_gray(pred_path, size=gt.shape[0])

        y = (gt.reshape(-1) > 0.5).astype(np.uint8)
        s = pred.reshape(-1).astype(np.float32)
        if max_pixels > 0 and y.size > max_pixels:
            idx = rng.choice(y.size, size=max_pixels, replace=False)
            y = y[idx]
            s = s[idx]
        pixel_true_chunks.append(y)
        pixel_score_chunks.append(s)
        image_true.append(int(row["label"]))
        image_score.append(float(np.percentile(pred, 99.0)))

    pixel_true = np.concatenate(pixel_true_chunks)
    pixel_score = np.concatenate(pixel_score_chunks)
    image_true_arr = np.asarray(image_true, dtype=np.uint8)
    image_score_arr = np.asarray(image_score, dtype=np.float32)
    return {
        "rows": len(manifest_rows),
        "missing_predictions": missing,
        "pixel_auroc": roc_auc(pixel_true, pixel_score),
        "pixel_ap": average_precision(pixel_true, pixel_score),
        "pixel_f1max": f1_max(pixel_true, pixel_score),
        "image_auroc": roc_auc(image_true_arr, image_score_arr),
        "image_ap": average_precision(image_true_arr, image_score_arr),
        "image_f1max": f1_max(image_true_arr, image_score_arr),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate predicted masks on pseudo zero-shot holdout data.")
    parser.add_argument("--manifest", type=Path, default=Path("outputs/proxy_zero_shot/pseudo_dataset/manifest.csv"))
    parser.add_argument("--dataset-root", type=Path, default=Path("outputs/proxy_zero_shot/pseudo_dataset"))
    parser.add_argument("--candidates", nargs="+", type=Path, required=True)
    parser.add_argument("--names", nargs="*", default=None)
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/proxy_zero_shot/proxy_metrics.csv"))
    parser.add_argument("--max-pixels-per-image", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260630)
    parser.add_argument(
        "--allow-legacy-view-paths",
        action="store_true",
        help="Also accept A-board style class/sample/view masks. Use only for format smoke tests, not B-board proxy scoring.",
    )
    args = parser.parse_args()

    with args.manifest.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    names = args.names if args.names else [p.stem for p in args.candidates]
    if len(names) != len(args.candidates):
        raise ValueError("--names length must match --candidates")

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, str | float | int]] = []
    with tempfile.TemporaryDirectory() as td:
        tmp_root = Path(td)
        for name, candidate in zip(names, args.candidates):
            pred_root = resolve_prediction_root(candidate, tmp_root)
            metrics = evaluate_candidate(
                rows,
                args.dataset_root,
                pred_root,
                args.max_pixels_per_image,
                args.seed,
                allow_legacy_view_paths=args.allow_legacy_view_paths,
            )
            metrics = {k: ("" if isinstance(v, float) and not math.isfinite(v) else v) for k, v in metrics.items()}
            results.append({"candidate": name, "path": candidate.as_posix(), **metrics})
            print(name, metrics)

    fieldnames = ["candidate", "path", "rows", "missing_predictions", "pixel_auroc", "pixel_ap", "pixel_f1max", "image_auroc", "image_ap", "image_f1max"]
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(args.output_csv)


if __name__ == "__main__":
    main()
