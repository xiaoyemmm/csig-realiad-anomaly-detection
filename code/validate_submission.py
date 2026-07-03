from __future__ import annotations

import argparse
import csv
import sys
import zipfile
from collections import Counter
from pathlib import Path

import cv2

EXPECTED_SAMPLES = 750
EXPECTED_MASKS = 3750
IMAGE_SIZE = (448, 448)
VIEWS = {"0", "1", "2", "3", "4"}


def read_csv_from_zip(zip_path: Path) -> list[dict[str, str]]:
    with zipfile.ZipFile(zip_path) as z:
        with z.open("submission.csv") as f:
            text = f.read().decode("utf-8-sig").splitlines()
    return list(csv.DictReader(text))


def validate_zip(zip_path: Path, expected_samples: int, expected_masks: int) -> list[str]:
    errors: list[str] = []
    if not zip_path.exists():
        return [f"missing zip: {zip_path}"]

    with zipfile.ZipFile(zip_path) as z:
        bad = z.testzip()
        if bad is not None:
            errors.append(f"corrupt zip entry: {bad}")
        names = z.namelist()
        if "submission.csv" not in names:
            errors.append("missing submission.csv at zip root")
        extra_roots = [n for n in names if n.startswith("./") or n.startswith("outputs/") or n.startswith("submissions/")]
        if extra_roots:
            errors.append(f"unexpected top-level path prefix examples: {extra_roots[:5]}")
        masks = [n for n in names if n.startswith("predicted_masks/") and n.endswith("_mask.png")]
        if len(masks) != expected_masks:
            errors.append(f"mask count {len(masks)} != expected {expected_masks}")
        bad_masks = []
        view_counter: Counter[str] = Counter()
        for name in masks:
            parts = name.split("/")
            if len(parts) != 4:
                bad_masks.append(name)
                continue
            stem = Path(parts[-1]).stem
            view = stem.replace("_mask", "")
            view_counter[view] += 1
            if view not in VIEWS:
                bad_masks.append(name)
        if bad_masks:
            errors.append(f"bad mask paths examples: {bad_masks[:5]}")
        for view in sorted(VIEWS):
            expected_per_view = expected_masks // len(VIEWS)
            if view_counter[view] != expected_per_view:
                errors.append(f"view {view} mask count {view_counter[view]} != {expected_per_view}")

        if "submission.csv" in names:
            with z.open("submission.csv") as f:
                rows = list(csv.DictReader(f.read().decode("utf-8-sig").splitlines()))
            if not rows:
                errors.append("submission.csv has no rows")
            elif set(rows[0].keys() or []) != {"group_folder", "anomaly_score"}:
                errors.append(f"bad csv columns: {rows[0].keys()}")
            if len(rows) != expected_samples:
                errors.append(f"csv rows {len(rows)} != expected {expected_samples}")
            seen = set()
            duplicates = []
            for row in rows:
                group = row.get("group_folder", "")
                if group in seen:
                    duplicates.append(group)
                seen.add(group)
                try:
                    score = float(row.get("anomaly_score", "nan"))
                except ValueError:
                    errors.append(f"non-float score for {group}: {row.get('anomaly_score')}")
                    continue
                if not (score == score and score >= 0):
                    errors.append(f"invalid score for {group}: {score}")
            if duplicates:
                errors.append(f"duplicate groups examples: {duplicates[:5]}")
            missing_group_masks = []
            mask_groups = {"/".join(n.split("/")[1:3]) for n in masks}
            for group in seen:
                if group not in mask_groups:
                    missing_group_masks.append(group)
            if missing_group_masks:
                errors.append(f"groups without masks examples: {missing_group_masks[:5]}")
    return errors


def validate_output_dir(output_dir: Path, expected_samples: int, expected_masks: int) -> list[str]:
    errors: list[str] = []
    csv_path = output_dir / "submission.csv"
    masks_root = output_dir / "predicted_masks"
    if not csv_path.exists():
        errors.append(f"missing {csv_path}")
    if not masks_root.exists():
        errors.append(f"missing {masks_root}")
    masks = sorted(masks_root.rglob("*_mask.png")) if masks_root.exists() else []
    if len(masks) != expected_masks:
        errors.append(f"mask count {len(masks)} != expected {expected_masks}")
    bad_images = []
    for mask_path in masks[: min(len(masks), 100)]:
        img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if img is None or img.shape != IMAGE_SIZE:
            bad_images.append(f"{mask_path}:{None if img is None else img.shape}")
    if bad_images:
        errors.append(f"bad mask image examples: {bad_images[:5]}")
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != expected_samples:
            errors.append(f"csv rows {len(rows)} != expected {expected_samples}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate CSIG IAD submission zip or output directory.")
    parser.add_argument("path", type=Path, help="submission .zip or output directory")
    parser.add_argument("--expected-samples", type=int, default=EXPECTED_SAMPLES)
    parser.add_argument("--expected-masks", type=int, default=EXPECTED_MASKS)
    args = parser.parse_args()

    if args.path.suffix.lower() == ".zip":
        errors = validate_zip(args.path, args.expected_samples, args.expected_masks)
    else:
        errors = validate_output_dir(args.path, args.expected_samples, args.expected_masks)

    if errors:
        print("INVALID")
        for err in errors:
            print(f"- {err}")
        sys.exit(1)
    print("VALID")
    print(args.path)


if __name__ == "__main__":
    main()
