from __future__ import annotations

import argparse
import csv
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_SIZE = (448, 448)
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


@dataclass(frozen=True)
class Manifest:
    classes: list[str]
    train_images: list[ViewItem]
    test_views: list[ViewItem]
    groups: list[str]


def _iter_view_items(root: Path) -> list[ViewItem]:
    items: list[ViewItem] = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for sample_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            for view in VIEWS:
                image_path = sample_dir / f"{view}.png"
                if image_path.exists():
                    items.append(
                        ViewItem(
                            class_name=class_dir.name,
                            sample_id=sample_dir.name,
                            view=view,
                            image_path=image_path.resolve(),
                        )
                    )
    return items


def build_manifest(train_root: Path, test_root: Path) -> Manifest:
    train_images = _iter_view_items(train_root)
    test_views = _iter_view_items(test_root)
    classes = sorted({item.class_name for item in train_images} | {item.class_name for item in test_views})
    groups = sorted({item.group for item in test_views})
    return Manifest(classes=classes, train_images=train_images, test_views=test_views, groups=groups)


def write_manifest_csv(items: list[ViewItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["group_folder", "class_name", "sample_id", "view", "image_path"],
        )
        writer.writeheader()
        for item in items:
            writer.writerow(
                {
                    "group_folder": item.group,
                    "class_name": item.class_name,
                    "sample_id": item.sample_id,
                    "view": item.view,
                    "image_path": item.image_path.as_posix(),
                }
            )


def read_view_scores(path: Path | None) -> dict[tuple[str, int], float]:
    if path is None or not path.exists():
        return {}
    scores: dict[tuple[str, int], float] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            group = row.get("group_folder") or row.get("group") or ""
            view = int(row.get("view", "0"))
            score = float(row.get("score") or row.get("anomaly_score") or 0.0)
            scores[(group, view)] = score
    return scores


def _load_map(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
    else:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(path)
        arr = img.astype(np.float32)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def find_map_path(maps_root: Path, item: ViewItem) -> Path | None:
    stem_candidates = [f"{item.view}", f"{item.view}_mask", f"{item.sample_id}_{item.view}"]
    suffixes = [".npy", ".png", ".jpg", ".jpeg", ".tif", ".tiff"]
    dirs = [
        maps_root / item.class_name / item.sample_id,
        maps_root / item.group,
        maps_root,
    ]
    for directory in dirs:
        for stem in stem_candidates:
            for suffix in suffixes:
                candidate = directory / f"{stem}{suffix}"
                if candidate.exists():
                    return candidate
    return None


def normalize_sparse_mask(
    arr: np.ndarray,
    keep_percentile: float = 99.0,
    output_size: tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.size == 0 or float(arr.max()) <= float(arr.min()):
        return np.zeros(output_size, dtype=np.uint8)
    if keep_percentile > 0:
        cutoff = float(np.percentile(arr, keep_percentile))
        arr = np.where(arr >= cutoff, arr, 0.0)
    hi = float(arr.max())
    if hi <= 0:
        return np.zeros(output_size, dtype=np.uint8)
    arr = np.clip(arr / hi, 0.0, 1.0)
    mask = cv2.resize(arr, output_size, interpolation=cv2.INTER_CUBIC)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=0.8, sigmaY=0.8)
    return np.clip(mask * 255.0, 0, 255).astype(np.uint8)


def aggregate_group_scores(manifest: Manifest, view_scores: dict[tuple[str, int], float]) -> dict[str, float]:
    out: dict[str, float] = {}
    by_group: dict[str, list[float]] = {group: [] for group in manifest.groups}
    for item in manifest.test_views:
        by_group[item.group].append(float(view_scores.get((item.group, item.view), 0.0)))
    for group, values in by_group.items():
        if not values:
            out[group] = 0.0
            continue
        ordered = sorted(values, reverse=True)
        top1 = ordered[0]
        top2 = ordered[1] if len(ordered) > 1 else top1
        out[group] = float(0.70 * top1 + 0.20 * top2 + 0.10 * np.mean(values))
    return out


def make_zip(output_dir: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(output_dir / "submission.csv", "submission.csv")
        for mask_path in sorted((output_dir / "predicted_masks").rglob("*_mask.png")):
            z.write(mask_path, mask_path.relative_to(output_dir).as_posix())


def convert_external_maps(
    manifest: Manifest,
    maps_root: Path,
    output_dir: Path,
    zip_path: Path,
    view_scores_csv: Path | None = None,
    normal_score_threshold: float = 0.0,
    mask_keep_percentile: float = 99.0,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    masks_root = output_dir / "predicted_masks"
    masks_root.mkdir(parents=True, exist_ok=True)

    view_scores = read_view_scores(view_scores_csv)
    for item in manifest.test_views:
        out_sample = masks_root / item.class_name / item.sample_id
        out_sample.mkdir(parents=True, exist_ok=True)
        score = float(view_scores.get((item.group, item.view), 0.0))
        map_path = find_map_path(maps_root, item)
        if map_path is None or score <= normal_score_threshold:
            mask = np.zeros(IMAGE_SIZE, dtype=np.uint8)
        else:
            mask = normalize_sparse_mask(_load_map(map_path), keep_percentile=mask_keep_percentile)
        cv2.imwrite(str(out_sample / f"{item.view}_mask.png"), mask)

    group_scores = aggregate_group_scores(manifest, view_scores)
    with (output_dir / "submission.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group_folder", "anomaly_score"])
        for group in manifest.groups:
            writer.writerow([group, max(0.0, min(1.0, group_scores.get(group, 0.0)))])

    make_zip(output_dir, zip_path)
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="CSIG Real-IAD submission adapter utilities.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest_parser = subparsers.add_parser("manifest")
    manifest_parser.add_argument("--train-root", type=Path, required=True)
    manifest_parser.add_argument("--test-root", type=Path, required=True)
    manifest_parser.add_argument("--output-csv", type=Path, required=True)

    convert_parser = subparsers.add_parser("convert-maps")
    convert_parser.add_argument("--train-root", type=Path, required=True)
    convert_parser.add_argument("--test-root", type=Path, required=True)
    convert_parser.add_argument("--maps-root", type=Path, required=True)
    convert_parser.add_argument("--view-scores-csv", type=Path, default=None)
    convert_parser.add_argument("--output-dir", type=Path, required=True)
    convert_parser.add_argument("--zip-path", type=Path, required=True)
    convert_parser.add_argument("--normal-score-threshold", type=float, default=0.0)
    convert_parser.add_argument("--mask-keep-percentile", type=float, default=99.0)

    args = parser.parse_args()
    manifest = build_manifest(args.train_root, args.test_root)
    if args.command == "manifest":
        write_manifest_csv(manifest.test_views, args.output_csv)
        print(f"wrote {args.output_csv} rows={len(manifest.test_views)}")
    elif args.command == "convert-maps":
        zip_path = convert_external_maps(
            manifest=manifest,
            maps_root=args.maps_root,
            output_dir=args.output_dir,
            zip_path=args.zip_path,
            view_scores_csv=args.view_scores_csv,
            normal_score_threshold=args.normal_score_threshold,
            mask_keep_percentile=args.mask_keep_percentile,
        )
        print(zip_path)


if __name__ == "__main__":
    main()
