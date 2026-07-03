from __future__ import annotations

import argparse
import csv
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2

import dinov2_patchcore
from evaluate_proxy_masks import evaluate_candidate


VIEWS = range(5)


@dataclass(frozen=True)
class ProxyRow:
    proxy_group: str
    class_name: str
    sample_id: str
    view: int
    prediction_mask: str


def _proxy_suffix(row: dict[str, str]) -> str:
    image_name = Path(row["image"]).stem
    if f"{row['view']}_" in image_name:
        return image_name.split(f"{row['view']}_", 1)[1]
    return row.get("defect_type") or image_name


def read_manifest(manifest_csv: Path) -> list[dict[str, str]]:
    with manifest_csv.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def materialize_proxy_as_multiview_samples(
    manifest_csv: Path,
    dataset_root: Path,
    output_test_root: Path,
) -> list[ProxyRow]:
    """Convert single-view proxy images to DINOv2's class/sample/0..4 layout.

    Each proxy row becomes one pseudo sample. The target view image is copied to
    all five view slots so existing multiview DINOv2 code can run unchanged;
    only the target view mask is used when adapting predictions back.
    """
    if output_test_root.exists():
        shutil.rmtree(output_test_root)
    output_test_root.mkdir(parents=True, exist_ok=True)
    rows_out: list[ProxyRow] = []
    for row in read_manifest(manifest_csv):
        class_name = row["class_name"]
        sample_id = row["sample_id"]
        view = int(row["view"])
        suffix = _proxy_suffix(row)
        proxy_group = f"{class_name}/{sample_id}__v{view}__{suffix}"
        src = dataset_root / "images" / row["image"]
        if not src.exists():
            raise FileNotFoundError(src)
        sample_dir = output_test_root / class_name / f"{sample_id}__v{view}__{suffix}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        for out_view in VIEWS:
            shutil.copy2(src, sample_dir / f"{out_view}.png")
        rows_out.append(
            ProxyRow(
                proxy_group=proxy_group,
                class_name=class_name,
                sample_id=sample_id,
                view=view,
                prediction_mask=row.get("prediction_mask") or row["mask"],
            )
        )
    return rows_out


def adapt_predictions_back_to_proxy(rows: list[ProxyRow], prediction_root: Path, output_root: Path) -> int:
    masks_out = output_root / "predicted_masks"
    if masks_out.exists():
        shutil.rmtree(masks_out)
    masks_out.mkdir(parents=True, exist_ok=True)
    copied = 0
    for row in rows:
        src = prediction_root / "predicted_masks" / row.class_name / row.proxy_group.split("/", 1)[1] / f"{row.view}_mask.png"
        if not src.exists():
            continue
        dst = masks_out / row.prediction_mask
        dst.parent.mkdir(parents=True, exist_ok=True)
        img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(src)
        if img.shape != (448, 448):
            img = cv2.resize(img, (448, 448), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst), img)
        copied += 1
    return copied


def select_proxy_rows_for_dinov2_limits(
    rows: list[ProxyRow],
    proxy_test_root: Path,
    limit_classes: int | None,
    limit_test_samples: int | None,
) -> list[ProxyRow]:
    selected_groups: set[str] = set()
    class_dirs = sorted(p for p in proxy_test_root.iterdir() if p.is_dir())
    if limit_classes is not None:
        class_dirs = class_dirs[:limit_classes]
    for class_dir in class_dirs:
        sample_dirs = sorted(p for p in class_dir.iterdir() if p.is_dir())
        if limit_test_samples is not None:
            sample_dirs = sample_dirs[:limit_test_samples]
        for sample_dir in sample_dirs:
            selected_groups.add(f"{class_dir.name}/{sample_dir.name}")
    return [row for row in rows if row.proxy_group in selected_groups]


def filter_manifest_rows_for_proxy_rows(
    manifest_rows: list[dict[str, str]],
    selected_rows: list[ProxyRow],
) -> list[dict[str, str]]:
    keys = {(row.class_name, row.sample_id, row.view, row.prediction_mask) for row in selected_rows}
    return [
        row
        for row in manifest_rows
        if (row["class_name"], row["sample_id"], int(row["view"]), row.get("prediction_mask") or row["mask"]) in keys
    ]


def contest_like_score(metrics: dict[str, float | int | str]) -> dict[str, float]:
    def f(key: str) -> float:
        try:
            return float(metrics[key])
        except Exception:
            return float("nan")

    s_cls = 100.0 * (f("image_auroc") + f("image_ap")) / 2.0
    s_seg = 100.0 * (f("pixel_auroc") + f("pixel_ap") + f("pixel_f1max")) / 3.0
    proxy_score = 0.3 * s_cls + 0.5 * s_seg
    return {
        "s_cls": 0.0 if not math.isfinite(s_cls) else round(s_cls, 6),
        "s_seg": 0.0 if not math.isfinite(s_seg) else round(s_seg, 6),
        "proxy_score": 0.0 if not math.isfinite(proxy_score) else round(proxy_score, 6),
    }


def run(args: argparse.Namespace) -> Path:
    rows_for_adapter = materialize_proxy_as_multiview_samples(
        args.manifest,
        args.dataset_root,
        args.proxy_test_root,
    )

    dinov2_args = argparse.Namespace(
        train_root=args.train_root,
        test_root=args.proxy_test_root,
        output_dir=args.dinov2_output,
        zip_path=args.dinov2_output / "proxy_dinov2.zip",
        model=args.model,
        device=args.device,
        threads=args.threads,
        feature_layers=args.feature_layers,
        multi_scales=args.multi_scales,
        model_size=args.model_size,
        patch_grid=args.patch_grid,
        image_size=448,
        max_patches_per_view=args.max_patches_per_view,
        distance_chunk=args.distance_chunk,
        memory_selection=args.memory_selection,
        coreset_proj_dim=args.coreset_proj_dim,
        coreset_buckets=args.coreset_buckets,
        memory_dir=args.memory_dir,
        limit_classes=args.limit_classes,
        limit_train_samples=args.limit_train_samples,
        limit_test_samples=args.limit_test_samples,
        patch_blur=args.patch_blur,
        output_blur=args.output_blur,
        score_percentile=args.score_percentile,
        max_score_weight=args.max_score_weight,
        top1_weight=args.top1_weight,
        top2_weight=args.top2_weight,
        score_scale=args.score_scale,
        score_transform=args.score_transform,
        class_weights=None,
        view_weights=None,
        tta=args.tta,
        tta_ops=args.tta_ops,
        save_raw_distances=args.save_raw_distances,
        load_raw_distances=False,
        raw_only=False,
        raw_distances_dir=args.raw_distances_dir,
        save_dist_stats=True,
        dist_stats_file=args.dist_stats_file,
        heatmap_normalization=args.heatmap_normalization,
        global_heatmap_scale=args.global_heatmap_scale,
        global_heatmap_baseline=args.global_heatmap_baseline,
    )
    dinov2_patchcore.run(dinov2_args)

    selected_rows = select_proxy_rows_for_dinov2_limits(
        rows_for_adapter,
        args.proxy_test_root,
        limit_classes=args.limit_classes,
        limit_test_samples=args.limit_test_samples,
    )
    copied = adapt_predictions_back_to_proxy(selected_rows, args.dinov2_output, args.adapted_output)
    manifest_rows = filter_manifest_rows_for_proxy_rows(read_manifest(args.manifest), selected_rows)
    metrics = evaluate_candidate(
        manifest_rows,
        args.dataset_root,
        args.adapted_output,
        max_pixels=args.max_pixels_per_image,
        seed=args.seed,
        allow_legacy_view_paths=False,
    )
    scored = contest_like_score(metrics)
    args.metrics_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "candidate",
        "proxy_score",
        "s_cls",
        "s_seg",
        "copied_proxy_masks",
        "rows",
        "missing_predictions",
        "pixel_auroc",
        "pixel_ap",
        "pixel_f1max",
        "image_auroc",
        "image_ap",
        "image_f1max",
    ]
    with args.metrics_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({"candidate": args.name, "copied_proxy_masks": copied, **metrics, **scored})
    print(args.metrics_csv)
    print({"copied_proxy_masks": copied, **metrics, **scored})
    return args.metrics_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DINOv2 PatchCore on pseudo-anomaly proxy images.")
    parser.add_argument("--manifest", type=Path, default=Path("outputs/proxy_dinov2_real/pseudo_dataset/manifest.csv"))
    parser.add_argument("--dataset-root", type=Path, default=Path("outputs/proxy_dinov2_real/pseudo_dataset"))
    parser.add_argument("--train-root", type=Path, default=Path("data/extracted/Train/Train"))
    parser.add_argument("--proxy-test-root", type=Path, default=Path("outputs/proxy_dinov2_real/proxy_test_root"))
    parser.add_argument("--dinov2-output", type=Path, default=Path("outputs/proxy_dinov2_real/dinov2_proxy_pred"))
    parser.add_argument("--adapted-output", type=Path, default=Path("outputs/proxy_dinov2_real/dinov2_proxy_adapted"))
    parser.add_argument("--metrics-csv", type=Path, default=Path("outputs/proxy_dinov2_real/dinov2_proxy_metrics.csv"))
    parser.add_argument("--name", default="dinov2_proxy")
    parser.add_argument("--max-pixels-per-image", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260630)

    parser.add_argument("--model", default="dinov2_vits14", choices=["dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--feature-layers", default=None)
    parser.add_argument("--multi-scales", default="1.0")
    parser.add_argument("--model-size", type=int, default=224)
    parser.add_argument("--patch-grid", type=int, default=16)
    parser.add_argument("--max-patches-per-view", type=int, default=4096)
    parser.add_argument("--distance-chunk", type=int, default=512)
    parser.add_argument("--memory-selection", choices=["random", "rp_coreset", "kcenter"], default="rp_coreset")
    parser.add_argument("--coreset-proj-dim", type=int, default=16)
    parser.add_argument("--coreset-buckets", type=int, default=256)
    parser.add_argument("--memory-dir", type=Path, default=None)
    parser.add_argument("--limit-classes", type=int, default=None)
    parser.add_argument("--limit-train-samples", type=int, default=None)
    parser.add_argument("--limit-test-samples", type=int, default=None)
    parser.add_argument("--patch-blur", type=float, default=0.6)
    parser.add_argument("--output-blur", type=float, default=0.4)
    parser.add_argument("--score-percentile", type=float, default=99.0)
    parser.add_argument("--max-score-weight", type=float, default=0.10)
    parser.add_argument("--top1-weight", type=float, default=0.70)
    parser.add_argument("--top2-weight", type=float, default=0.20)
    parser.add_argument("--score-scale", type=float, default=0.08)
    parser.add_argument("--score-transform", choices=["exp", "none"], default="exp")
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--tta-ops", default="hflip,rot180")
    parser.add_argument("--save-raw-distances", action="store_true")
    parser.add_argument("--raw-distances-dir", type=Path, default=None)
    parser.add_argument("--dist-stats-file", type=Path, default=None)
    parser.add_argument("--heatmap-normalization", choices=["per_image", "global"], default="global")
    parser.add_argument("--global-heatmap-scale", type=float, default=1.15)
    parser.add_argument("--global-heatmap-baseline", type=float, default=0.30)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
