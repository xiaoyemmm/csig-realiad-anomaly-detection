from __future__ import annotations

import argparse
import csv
from collections import Counter
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

VIEWS = range(5)


@dataclass(frozen=True)
class ViewItem:
    class_name: str
    sample_id: str
    view: int
    image_path: Path

    @property
    def group(self) -> str:
        return f"{self.class_name}/{self.sample_id}"


def read_split(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def iter_holdout_views(train_root: Path, holdout_classes: list[str], max_samples_per_class: int | None) -> list[ViewItem]:
    items: list[ViewItem] = []
    for class_name in sorted(holdout_classes):
        sample_dirs = sorted(p for p in (train_root / class_name).iterdir() if p.is_dir())
        if max_samples_per_class is not None:
            sample_dirs = sample_dirs[:max_samples_per_class]
        for sample_dir in sample_dirs:
            for view in VIEWS:
                path = sample_dir / f"{view}.png"
                if path.exists():
                    items.append(ViewItem(class_name, sample_dir.name, view, path))
    return items


def resize_for_proxy(img: np.ndarray, size: int) -> np.ndarray:
    if img.shape[:2] == (size, size):
        return img
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def random_blob_mask(h: int, w: int, rng: random.Random, min_area: float, max_area: float) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    target_area = rng.uniform(min_area, max_area) * h * w
    cx, cy = rng.randint(w // 8, 7 * w // 8), rng.randint(h // 8, 7 * h // 8)
    axes = (
        max(3, int(np.sqrt(target_area) * rng.uniform(0.35, 0.9))),
        max(3, int(np.sqrt(target_area) * rng.uniform(0.35, 0.9))),
    )
    angle = rng.uniform(0, 180)
    cv2.ellipse(mask, (cx, cy), axes, angle, 0, 360, 255, -1)
    for _ in range(rng.randint(1, 4)):
        dx, dy = rng.randint(-axes[0], axes[0]), rng.randint(-axes[1], axes[1])
        cv2.circle(mask, (np.clip(cx + dx, 0, w - 1), np.clip(cy + dy, 0, h - 1)), rng.randint(3, max(4, min(axes))), 255, -1)
    kernel = np.ones((rng.choice([3, 5, 7]), rng.choice([3, 5, 7])), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def random_scratch_mask(h: int, w: int, rng: random.Random) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    for _ in range(rng.randint(1, 4)):
        x1, y1 = rng.randint(0, w - 1), rng.randint(0, h - 1)
        length = rng.randint(max(12, w // 12), max(16, w // 3))
        angle = rng.uniform(0, 2 * np.pi)
        x2 = int(np.clip(x1 + length * np.cos(angle), 0, w - 1))
        y2 = int(np.clip(y1 + length * np.sin(angle), 0, h - 1))
        cv2.line(mask, (x1, y1), (x2, y2), 255, rng.randint(1, 5), cv2.LINE_AA)
    return cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)


def apply_defect(img: np.ndarray, rng: random.Random, source_pool: list[Path]) -> tuple[np.ndarray, np.ndarray, str]:
    h, w = img.shape[:2]
    mode = rng.choice(["cutpaste", "texture", "scratch", "stain", "color_shift"])
    out = img.copy()

    if mode == "scratch":
        mask = random_scratch_mask(h, w, rng)
        color = rng.choice([(255, 255, 255), (0, 0, 0), (40, 40, 40)])
        overlay = np.full_like(out, color, dtype=np.uint8)
        alpha = rng.uniform(0.35, 0.8)
        out = np.where(mask[..., None] > 0, (alpha * overlay + (1 - alpha) * out).astype(np.uint8), out)
        return out, mask, mode

    mask = random_blob_mask(h, w, rng, min_area=0.001, max_area=0.05)
    if mode == "cutpaste" and source_pool:
        src_path = Path(rng.choice(source_pool))
        src = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        if src is None:
            src = img
        src = resize_for_proxy(src, min(h, w))
        src = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA)
        tx, ty = rng.randint(-w // 5, w // 5), rng.randint(-h // 5, h // 5)
        patch = np.roll(src, shift=(ty, tx), axis=(0, 1))
        out = np.where(mask[..., None] > 0, patch, out)
    elif mode == "texture":
        noise = rng.normalvariate(0, 1)
        tex = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(127 + 20 * noise, rng.uniform(20, 70), size=out.shape)
        tex = cv2.GaussianBlur(np.clip(tex, 0, 255).astype(np.uint8), (0, 0), rng.uniform(0.6, 2.0))
        alpha = rng.uniform(0.35, 0.75)
        out = np.where(mask[..., None] > 0, (alpha * tex + (1 - alpha) * out).astype(np.uint8), out)
    elif mode == "stain":
        stain = out.astype(np.float32)
        stain *= rng.uniform(0.45, 0.85)
        stain += rng.uniform(-20, 20)
        out = np.where(mask[..., None] > 0, np.clip(stain, 0, 255).astype(np.uint8), out)
    else:
        shift = np.array([rng.randint(-70, 70), rng.randint(-70, 70), rng.randint(-70, 70)], dtype=np.int16)
        shifted = np.clip(out.astype(np.int16) + shift, 0, 255).astype(np.uint8)
        out = np.where(mask[..., None] > 0, shifted, out)
    return out, mask, mode


def main() -> None:
    parser = argparse.ArgumentParser(description="Build pseudo anomaly data for zero-shot proxy validation.")
    parser.add_argument("--train-root", type=Path, default=Path("data/extracted/Train/Train"))
    parser.add_argument("--split-json", type=Path, default=Path("outputs/proxy_zero_shot/holdout_split.json"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/proxy_zero_shot/pseudo_dataset"))
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--max-samples-per-class", type=int, default=20)
    parser.add_argument("--variants-per-view", type=int, default=1)
    parser.add_argument("--include-normal", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=20260630)
    args = parser.parse_args()

    split = read_split(args.split_json)
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    items = iter_holdout_views(args.train_root, split["holdout_classes"], args.max_samples_per_class)
    source_pool = [item.image_path for item in items]

    if args.output_root.exists():
        shutil.rmtree(args.output_root)
    images_root = args.output_root / "images"
    masks_root = args.output_root / "masks"
    images_root.mkdir(parents=True, exist_ok=True)
    masks_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str | int]] = []
    for item in items:
        img = cv2.imread(str(item.image_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = resize_for_proxy(img, args.image_size)
        reference_rel = Path(item.class_name) / item.sample_id / f"{item.view}_normal.png"
        if args.include_normal:
            out_rel = reference_rel
            mask_rel = Path(item.class_name) / item.sample_id / f"{item.view}_normal_mask.png"
            (images_root / out_rel).parent.mkdir(parents=True, exist_ok=True)
            (masks_root / mask_rel).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(images_root / out_rel), img)
            cv2.imwrite(str(masks_root / mask_rel), np.zeros((args.image_size, args.image_size), np.uint8))
            rows.append(
                {
                    "image": out_rel.as_posix(),
                    "reference_image": reference_rel.as_posix(),
                    "mask": mask_rel.as_posix(),
                    "prediction_mask": mask_rel.as_posix(),
                    "label": 0,
                    "class_name": item.class_name,
                    "sample_id": item.sample_id,
                    "view": item.view,
                    "defect_type": "normal",
                }
            )
        for variant in range(args.variants_per_view):
            defect, mask, defect_type = apply_defect(img, rng, source_pool)
            out_rel = Path(item.class_name) / item.sample_id / f"{item.view}_defect{variant}.png"
            mask_rel = Path(item.class_name) / item.sample_id / f"{item.view}_defect{variant}_mask.png"
            (images_root / out_rel).parent.mkdir(parents=True, exist_ok=True)
            (masks_root / mask_rel).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(images_root / out_rel), defect)
            cv2.imwrite(str(masks_root / mask_rel), mask)
            rows.append(
                {
                    "image": out_rel.as_posix(),
                    "reference_image": reference_rel.as_posix(),
                    "mask": mask_rel.as_posix(),
                    "prediction_mask": mask_rel.as_posix(),
                    "label": 1,
                    "class_name": item.class_name,
                    "sample_id": item.sample_id,
                    "view": item.view,
                    "defect_type": defect_type,
                }
            )

    manifest = args.output_root / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "reference_image",
                "mask",
                "prediction_mask",
                "label",
                "class_name",
                "sample_id",
                "view",
                "defect_type",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    by_class = Counter(str(row["class_name"]) for row in rows)
    missing_classes = [class_name for class_name in split["holdout_classes"] if class_name not in by_class]
    print(manifest)
    print(f"rows={len(rows)} images={images_root} masks={masks_root}")
    print(f"rows_by_class={dict(sorted(by_class.items()))}")
    if missing_classes:
        print(f"warning_missing_holdout_classes={missing_classes}")


if __name__ == "__main__":
    main()
