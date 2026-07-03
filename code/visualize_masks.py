from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CELL_W = 448
CELL_H = 520
VIEWS = range(5)


def read_rows(csv_path: Path) -> list[tuple[str, float]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return [(row["group_folder"], float(row["anomaly_score"])) for row in csv.DictReader(f)]


def load_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return np.zeros((448, 448, 3), dtype=np.uint8)
    img = cv2.resize(img, (448, 448), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_mask(path: Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return np.zeros((448, 448), dtype=np.uint8)
    return cv2.resize(mask, (448, 448), interpolation=cv2.INTER_AREA)


def overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    heat = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    blended = (0.58 * image + 0.42 * heat).astype(np.uint8)
    return blended


def mask_stats(mask: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(mask.mean()),
        "p95": float(np.percentile(mask, 95)),
        "p99": float(np.percentile(mask, 99)),
        "bright_ratio_128": float((mask >= 128).mean()),
        "bright_ratio_200": float((mask >= 200).mean()),
    }


def choose_groups(rows: list[tuple[str, float]], top_k: int, mid_k: int, low_k: int) -> list[tuple[str, float, str]]:
    rows = sorted(rows, key=lambda x: x[1])
    chosen: list[tuple[str, float, str]] = []
    for group, score in rows[:low_k]:
        chosen.append((group, score, "low"))
    if mid_k:
        mid_start = max(0, len(rows) // 2 - mid_k // 2)
        for group, score in rows[mid_start: mid_start + mid_k]:
            chosen.append((group, score, "mid"))
    for group, score in rows[-top_k:]:
        chosen.append((group, score, "top"))
    seen = set()
    unique = []
    for item in chosen:
        if item[0] not in seen:
            unique.append(item)
            seen.add(item[0])
    return unique


def make_panel(group: str, score: float, bucket: str, data_root: Path, output_dir: Path) -> tuple[Image.Image, list[dict[str, float | str]]]:
    cls, sample = group.split("/", 1)
    panel = Image.new("RGB", (CELL_W * 5, CELL_H), "white")
    draw = ImageDraw.Draw(panel)
    draw.text((8, 6), f"{bucket.upper()}  {group}  score={score:.6f}", fill=(0, 0, 0))
    stats_rows = []
    for view in VIEWS:
        img_path = data_root / cls / sample / f"{view}.png"
        mask_path = output_dir / "predicted_masks" / cls / sample / f"{view}_mask.png"
        image = load_rgb(img_path)
        mask = load_mask(mask_path)
        blended = overlay(image, mask)
        x = view * CELL_W
        panel.paste(Image.fromarray(blended), (x, 40))
        st = mask_stats(mask)
        stats_rows.append({"group_folder": group, "bucket": bucket, "view": str(view), **st})
        draw.text((x + 8, 492), f"v{view} mean={st['mean']:.1f} p99={st['p99']:.1f} br128={st['bright_ratio_128']:.3f}", fill=(0, 0, 0))
    return panel, stats_rows


def run(args: argparse.Namespace) -> Path:
    rows = read_rows(args.output_dir / "submission.csv")
    selected = choose_groups(rows, args.top_k, args.mid_k, args.low_k)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    all_stats = []
    manifest = []
    for idx, (group, score, bucket) in enumerate(selected):
        panel, stats_rows = make_panel(group, score, bucket, args.test_root, args.output_dir)
        safe = group.replace("/", "__")
        out_path = args.report_dir / f"{idx:02d}_{bucket}_{safe}.jpg"
        panel.save(out_path, quality=92)
        all_stats.extend(stats_rows)
        manifest.append({"group_folder": group, "score": score, "bucket": bucket, "image": str(out_path)})
    (args.report_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.report_dir / "mask_stats.json").write_text(json.dumps(all_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.report_dir)
    print(f"panels={len(manifest)} stats={len(all_stats)}")
    return args.report_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Create visual mask QA panels for CSIG IAD outputs.")
    parser.add_argument("--output-dir", type=Path, required=True, help="candidate output dir with submission.csv and predicted_masks/")
    parser.add_argument("--test-root", type=Path, default=Path("D:/tianchi_csig_iad/data/extracted/Test_A/Test_A"))
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--mid-k", type=int, default=4)
    parser.add_argument("--low-k", type=int, default=4)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
