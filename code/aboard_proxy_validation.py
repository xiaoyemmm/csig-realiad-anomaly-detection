from __future__ import annotations

import argparse
import csv
import math
import shutil
import tempfile
import zipfile
from pathlib import Path

import cv2

from evaluate_proxy_masks import evaluate_candidate


def extract_if_zip(path: Path, work_dir: Path, name: str) -> Path:
    if path.suffix.lower() != ".zip":
        return path
    out = work_dir / name
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as zf:
        zf.extractall(out)
    return out


def _copy_or_resize_mask(src: Path, dst: Path, size: int = 448) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(src)
    if img.shape != (size, size):
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), img)


def adapt_aboard_submission_to_proxy(aboard_root: Path, manifest_csv: Path, output_root: Path) -> int:
    masks_out = output_root / "predicted_masks"
    if masks_out.exists():
        shutil.rmtree(masks_out)
    masks_out.mkdir(parents=True, exist_ok=True)

    missing = 0
    with manifest_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            cls = row["class_name"]
            sample = row["sample_id"]
            view = int(row["view"])
            src = aboard_root / "predicted_masks" / cls / sample / f"{view}_mask.png"
            dst = masks_out / (row.get("prediction_mask") or row["mask"])
            if src.exists():
                _copy_or_resize_mask(src, dst)
            else:
                missing += 1
    return missing


def _float_or_nan(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def contest_like_score(metrics: dict[str, object]) -> dict[str, float]:
    image_auroc = _float_or_nan(metrics.get("image_auroc"))
    image_ap = _float_or_nan(metrics.get("image_ap"))
    pixel_auroc = _float_or_nan(metrics.get("pixel_auroc"))
    pixel_ap = _float_or_nan(metrics.get("pixel_ap"))
    pixel_f1max = _float_or_nan(metrics.get("pixel_f1max"))

    s_cls = 100.0 * (image_auroc + image_ap) / 2.0
    s_seg = 100.0 * (pixel_auroc + pixel_ap + pixel_f1max) / 3.0
    proxy_score = 0.3 * s_cls + 0.5 * s_seg
    return {
        "s_cls": 0.0 if not math.isfinite(s_cls) else round(s_cls, 6),
        "s_seg": 0.0 if not math.isfinite(s_seg) else round(s_seg, 6),
        "proxy_score": 0.0 if not math.isfinite(proxy_score) else round(proxy_score, 6),
    }


def read_manifest_rows(manifest_csv: Path) -> list[dict[str, str]]:
    with manifest_csv.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def evaluate_aboard_candidates(
    manifest_csv: Path,
    dataset_root: Path,
    candidates: list[Path],
    names: list[str],
    output_csv: Path,
    max_pixels_per_image: int,
    seed: int,
) -> list[dict[str, object]]:
    if len(candidates) != len(names):
        raise ValueError("names length must match candidates length")
    rows = read_manifest_rows(manifest_csv)
    results: list[dict[str, object]] = []
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        for idx, (name, candidate) in enumerate(zip(names, candidates)):
            aboard_root = extract_if_zip(candidate, work, f"candidate_{idx}")
            adapted = work / f"adapted_{idx}"
            path_missing = adapt_aboard_submission_to_proxy(aboard_root, manifest_csv, adapted)
            metrics = evaluate_candidate(
                rows,
                dataset_root,
                adapted,
                max_pixels=max_pixels_per_image,
                seed=seed,
                allow_legacy_view_paths=False,
            )
            scored = contest_like_score(metrics)
            result = {
                "candidate": name,
                "path": candidate.as_posix(),
                "source_missing_masks": path_missing,
                **metrics,
                **scored,
            }
            results.append(result)

    results.sort(key=lambda row: float(row["proxy_score"]), reverse=True)
    fieldnames = [
        "candidate",
        "path",
        "proxy_score",
        "s_cls",
        "s_seg",
        "rows",
        "source_missing_masks",
        "missing_predictions",
        "pixel_auroc",
        "pixel_ap",
        "pixel_f1max",
        "image_auroc",
        "image_ap",
        "image_f1max",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            clean = {k: ("" if isinstance(row.get(k), float) and not math.isfinite(row[k]) else row.get(k, "")) for k in fieldnames}
            writer.writerow(clean)
    return results


def _default_candidates(root: Path) -> tuple[list[Path], list[str]]:
    specs = [
        ("old_best", root / "submissions/submission_scoreonly_old99_dinov2_1.zip"),
        (
            "dinov2_global",
            root / "submissions/submission_dinov2_vitb14_s448_g32_layers5-11_scales075-1_coreset_m8192_tta.zip",
        ),
        ("dinomaly", root / "submissions/submission_dinomaly_vitb_uni_a_full50k.zip"),
        ("dinomaly2", root / "submissions/submission_dinomaly2_vitb_a_full50k.zip"),
        ("fuse_old99_dinomaly", root / "submissions/submission_fuse_old99_score_dinomaly_mask_post.zip"),
        ("fuse_old99_dinomaly2", root / "submissions/submission_fuse_old99_score_dinomaly2_mask_post.zip"),
    ]
    names: list[str] = []
    paths: list[Path] = []
    for name, path in specs:
        if path.exists():
            names.append(name)
            paths.append(path)
    return paths, names


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate A-board submission zips on seen-class pseudo anomaly proxy.")
    parser.add_argument("--manifest", type=Path, default=Path("outputs/proxy_aboard_seen/pseudo_dataset/manifest.csv"))
    parser.add_argument("--dataset-root", type=Path, default=Path("outputs/proxy_aboard_seen/pseudo_dataset"))
    parser.add_argument("--candidates", nargs="*", type=Path, default=None)
    parser.add_argument("--names", nargs="*", default=None)
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/proxy_aboard_seen/aboard_proxy_metrics.csv"))
    parser.add_argument("--max-pixels-per-image", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260630)
    parser.add_argument("--use-default-candidates", action="store_true")
    args = parser.parse_args()

    if args.use_default_candidates:
        candidates, names = _default_candidates(Path.cwd())
    else:
        candidates = args.candidates or []
        names = args.names or [path.stem for path in candidates]
    if not candidates:
        raise SystemExit("no candidates found")
    results = evaluate_aboard_candidates(
        manifest_csv=args.manifest,
        dataset_root=args.dataset_root,
        candidates=candidates,
        names=names,
        output_csv=args.output_csv,
        max_pixels_per_image=args.max_pixels_per_image,
        seed=args.seed,
    )
    for row in results:
        print(
            f"{row['candidate']}: proxy_score={row['proxy_score']} "
            f"s_cls={row['s_cls']} s_seg={row['s_seg']} "
            f"PAP={row['pixel_ap']} PF1={row['pixel_f1max']}"
        )
    print(args.output_csv)


if __name__ == "__main__":
    main()
