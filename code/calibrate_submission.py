from __future__ import annotations

import argparse
import csv
import json
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_scores(csv_path: Path) -> list[tuple[str, float]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return [(row["group_folder"], float(row["anomaly_score"])) for row in csv.DictReader(f)]


def percentile_rank(values: list[float]) -> list[float]:
    if len(values) <= 1:
        return [0.0 for _ in values]
    order = np.argsort(np.asarray(values, dtype=np.float64), kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.linspace(0.0, 1.0, len(values))
    return ranks.tolist()


def calibrate_scores(rows: list[tuple[str, float]], mode: str, blend: float) -> tuple[list[tuple[str, float]], dict[str, dict[str, float]]]:
    by_class: dict[str, list[tuple[int, float]]] = defaultdict(list)
    raw_values = []
    for idx, (group, score) in enumerate(rows):
        cls = group.split("/", 1)[0]
        by_class[cls].append((idx, score))
        raw_values.append(score)

    global_rank = percentile_rank(raw_values)
    calibrated = [0.0] * len(rows)
    stats: dict[str, dict[str, float]] = {}

    for cls, items in by_class.items():
        indices = [idx for idx, _score in items]
        values = [score for _idx, score in items]
        arr = np.asarray(values, dtype=np.float64)
        cls_rank = percentile_rank(values)
        if mode == "class_rank":
            local = cls_rank
        elif mode == "class_zsigmoid":
            median = float(np.median(arr))
            mad = float(np.median(np.abs(arr - median))) + 1e-8
            z = (arr - median) / (1.4826 * mad)
            local = (1.0 / (1.0 + np.exp(-z))).tolist()
        elif mode == "hybrid":
            median = float(np.median(arr))
            mad = float(np.median(np.abs(arr - median))) + 1e-8
            z = (arr - median) / (1.4826 * mad)
            zsig = 1.0 / (1.0 + np.exp(-z))
            local = (0.5 * np.asarray(cls_rank) + 0.5 * zsig).tolist()
        else:
            raise ValueError(mode)
        for item_pos, idx in enumerate(indices):
            calibrated[idx] = blend * float(local[item_pos]) + (1.0 - blend) * float(global_rank[idx])
        stats[cls] = {
            "count": float(len(values)),
            "min": float(arr.min()),
            "median": float(np.median(arr)),
            "max": float(arr.max()),
            "mean": float(arr.mean()),
        }
    return [(group, max(0.0, min(1.0, calibrated[idx]))) for idx, (group, _score) in enumerate(rows)], stats


def make_zip(output_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(output_dir / "submission.csv", "submission.csv")
        for mask_path in sorted((output_dir / "predicted_masks").rglob("*_mask.png")):
            z.write(mask_path, mask_path.relative_to(output_dir).as_posix())


def run(args: argparse.Namespace) -> Path:
    source_dir = args.input_dir
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    masks_src = source_dir / "predicted_masks"
    masks_dst = output_dir / "predicted_masks"
    if masks_dst.exists():
        shutil.rmtree(masks_dst)
    shutil.copytree(masks_src, masks_dst)

    rows = read_scores(source_dir / "submission.csv")
    calibrated, stats = calibrate_scores(rows, args.mode, args.class_blend)
    with (output_dir / "submission.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group_folder", "anomaly_score"])
        writer.writerows(calibrated)
    payload = {
        "source": str(source_dir),
        "mode": args.mode,
        "class_blend": args.class_blend,
        "class_stats": stats,
    }
    (output_dir / "calibration_report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    make_zip(output_dir, args.zip_path)
    print(args.zip_path)
    print(f"rows={len(calibrated)} mode={args.mode} class_blend={args.class_blend}")
    return args.zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Class-wise score calibration for CSIG IAD submissions.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--zip-path", type=Path, required=True)
    parser.add_argument("--mode", choices=["class_rank", "class_zsigmoid", "hybrid"], default="hybrid")
    parser.add_argument("--class-blend", type=float, default=0.75, help="blend class-local calibrated score with global rank")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
