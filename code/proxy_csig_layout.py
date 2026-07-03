from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from pathlib import Path

VIEWS = range(5)


def safe_id(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    value = value.strip("._")
    return value or "item"


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
        return
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def export_seen_train_root(train_root: Path, split_json: Path, output_root: Path, copy: bool) -> None:
    split = json.loads(split_json.read_text(encoding="utf-8"))
    train_classes = split["train_classes"]
    if output_root.exists():
        shutil.rmtree(output_root)
    for class_name in train_classes:
        src_class = train_root / class_name
        if not src_class.exists():
            continue
        for src_img in sorted(src_class.glob("*/[0-4].png")):
            rel = src_img.relative_to(train_root)
            link_or_copy(src_img, output_root / rel, copy=copy)
    print(f"exported seen train root: {output_root} classes={len(train_classes)}")


def export_proxy_test_root(dataset_root: Path, manifest: Path, output_root: Path, mapping_csv: Path, copy: bool) -> None:
    rows = read_manifest(manifest)
    if output_root.exists():
        shutil.rmtree(output_root)
    mapping_csv.parent.mkdir(parents=True, exist_ok=True)
    mapped_rows: list[dict[str, str]] = []
    used_samples: set[tuple[str, str]] = set()

    for index, row in enumerate(rows):
        cls = row["class_name"]
        view = int(row["view"])
        image_stem = safe_id(Path(row["image"]).stem)
        proxy_sample = safe_id(f"{row['sample_id']}__{image_stem}__r{index:06d}")
        while (cls, proxy_sample) in used_samples:
            proxy_sample = f"{proxy_sample}_x"
        used_samples.add((cls, proxy_sample))

        src = dataset_root / "images" / row["image"]
        dst = output_root / cls / proxy_sample / f"{view}.png"
        link_or_copy(src, dst, copy=copy)
        mapped_rows.append(
            {
                "class_name": cls,
                "proxy_sample_id": proxy_sample,
                "view": str(view),
                "source_image": row["image"],
                "prediction_mask": row["prediction_mask"],
                "label": row["label"],
                "defect_type": row["defect_type"],
            }
        )

    with mapping_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "class_name",
                "proxy_sample_id",
                "view",
                "source_image",
                "prediction_mask",
                "label",
                "defect_type",
            ],
        )
        writer.writeheader()
        writer.writerows(mapped_rows)
    print(f"exported proxy test root: {output_root} rows={len(mapped_rows)} mapping={mapping_csv}")


def remap_predictions(mapping_csv: Path, source_root: Path, output_root: Path) -> None:
    rows = read_manifest(mapping_csv)
    masks_root = output_root / "predicted_masks"
    masks_root.mkdir(parents=True, exist_ok=True)
    copied = 0
    missing = 0
    for row in rows:
        cls = row["class_name"]
        sample = row["proxy_sample_id"]
        view = int(row["view"])
        candidates = [
            source_root / "predicted_masks" / cls / sample / f"{view}_mask.png",
            source_root / cls / sample / f"{view}_mask.png",
            source_root / cls / sample / f"{view}.png",
        ]
        src = next((path for path in candidates if path.exists()), None)
        if src is None:
            missing += 1
            continue
        dst = masks_root / row["prediction_mask"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1
    print(f"remapped predictions: copied={copied} missing={missing} output={output_root}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bridge pseudo proxy data and CSIG-style model inference layouts.")
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("export-seen-train")
    train_p.add_argument("--train-root", type=Path, required=True)
    train_p.add_argument("--split-json", type=Path, required=True)
    train_p.add_argument("--output-root", type=Path, required=True)
    train_p.add_argument("--copy", action="store_true")

    test_p = sub.add_parser("export-proxy-test")
    test_p.add_argument("--dataset-root", type=Path, required=True)
    test_p.add_argument("--manifest", type=Path, required=True)
    test_p.add_argument("--output-root", type=Path, required=True)
    test_p.add_argument("--mapping-csv", type=Path, required=True)
    test_p.add_argument("--copy", action="store_true")

    remap_p = sub.add_parser("remap-predictions")
    remap_p.add_argument("--mapping-csv", type=Path, required=True)
    remap_p.add_argument("--source-root", type=Path, required=True)
    remap_p.add_argument("--output-root", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "export-seen-train":
        export_seen_train_root(args.train_root, args.split_json, args.output_root, copy=args.copy)
    elif args.command == "export-proxy-test":
        export_proxy_test_root(args.dataset_root, args.manifest, args.output_root, args.mapping_csv, copy=args.copy)
    elif args.command == "remap-predictions":
        remap_predictions(args.mapping_csv, args.source_root, args.output_root)


if __name__ == "__main__":
    main()
