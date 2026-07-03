from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

VIEWS = range(5)


def list_classes(train_root: Path) -> list[str]:
    return sorted(p.name for p in train_root.iterdir() if p.is_dir())


def count_complete_samples(train_root: Path, class_name: str) -> int:
    count = 0
    for sample_dir in sorted((train_root / class_name).iterdir()):
        if sample_dir.is_dir() and all((sample_dir / f"{view}.png").exists() for view in VIEWS):
            count += 1
    return count


def make_split(train_root: Path, holdout_count: int, seed: int) -> dict:
    classes = list_classes(train_root)
    if holdout_count <= 0 or holdout_count >= len(classes):
        raise ValueError(f"holdout_count must be in [1, {len(classes) - 1}], got {holdout_count}")

    rng = random.Random(seed)
    shuffled = classes[:]
    rng.shuffle(shuffled)
    holdout = sorted(shuffled[:holdout_count])
    train = sorted(c for c in classes if c not in holdout)
    counts = {c: count_complete_samples(train_root, c) for c in classes}
    return {
        "seed": seed,
        "train_root": train_root.as_posix(),
        "class_count": len(classes),
        "holdout_count": holdout_count,
        "train_classes": train,
        "holdout_classes": holdout,
        "sample_counts": counts,
    }


def make_seen_split(train_root: Path, seed: int) -> dict:
    classes = list_classes(train_root)
    counts = {c: count_complete_samples(train_root, c) for c in classes}
    return {
        "protocol": "aboard_seen",
        "seed": seed,
        "train_root": train_root.as_posix(),
        "class_count": len(classes),
        "holdout_count": len(classes),
        "train_classes": classes,
        "holdout_classes": classes,
        "sample_counts": counts,
    }


def write_manifest(split: dict, output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_name", "role", "sample_count"])
        holdout = set(split["holdout_classes"])
        for class_name, count in sorted(split["sample_counts"].items()):
            writer.writerow([class_name, "holdout" if class_name in holdout else "train", count])


def main() -> None:
    parser = argparse.ArgumentParser(description="Create class-level holdout split for B-board zero-shot proxy validation.")
    parser.add_argument("--train-root", type=Path, default=Path("data/extracted/Train/Train"))
    parser.add_argument("--protocol", choices=["bboard_holdout", "aboard_seen"], default="bboard_holdout")
    parser.add_argument("--holdout-count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260630)
    parser.add_argument("--output-json", type=Path, default=Path("outputs/proxy_zero_shot/holdout_split.json"))
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/proxy_zero_shot/holdout_split.csv"))
    args = parser.parse_args()

    if args.protocol == "aboard_seen":
        split = make_seen_split(args.train_root, args.seed)
    else:
        split = make_split(args.train_root, args.holdout_count, args.seed)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")
    write_manifest(split, args.output_csv)
    print(args.output_json)
    print(args.output_csv)
    print(f"classes={split['class_count']} holdout={split['holdout_classes']}")


if __name__ == "__main__":
    main()
