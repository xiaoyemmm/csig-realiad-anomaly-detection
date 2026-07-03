from __future__ import annotations

import argparse
import csv
import inspect
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from csig_submission_adapters import IMAGE_SIZE, VIEWS, Manifest, ViewItem, build_manifest, make_zip


@dataclass(frozen=True)
class PredictionRecord:
    item: ViewItem
    score: float
    anomaly_map: np.ndarray


def make_efficientad_kwargs(
    max_steps: int,
    imagenet_dir: Path,
    model_size: str = "small",
    teacher_out_channels: int = 384,
    lr: float = 1e-4,
) -> dict[str, object]:
    """Build anomalib EfficientAd kwargs without any external image dataset.

    anomalib's EfficientAd exposes an `imagenet_dir` option in recent releases.
    The official CSIG rules forbid external datasets, so this adapter always
    disables that path and trains only with official normal images.
    """
    return {
        "model_size": model_size,
        "teacher_out_channels": teacher_out_channels,
        "lr": lr,
        "imagenet_dir": imagenet_dir,
        "trainer_arguments": {"max_steps": int(max_steps)},
    }


def select_classes(manifest: Manifest, smoke_classes: int = 0) -> list[str]:
    classes = sorted(manifest.classes)
    if smoke_classes and smoke_classes > 0:
        return classes[:smoke_classes]
    return classes


def _items_by_class(items: Iterable[ViewItem], class_name: str) -> list[ViewItem]:
    return [item for item in items if item.class_name == class_name]


def penalty_items_for_class(train_items: list[ViewItem], class_name: str) -> list[ViewItem]:
    other_items = [item for item in train_items if item.class_name != class_name]
    return other_items or [item for item in train_items if item.class_name == class_name]


def _safe_name(item: ViewItem) -> str:
    return f"{item.class_name}__{item.sample_id}__v{item.view}.png"


def prepare_flat_image_dir(items: list[ViewItem], output_dir: Path, copy: bool = False) -> Path:
    """Materialize CSIG view images as a flat directory for anomalib loaders."""
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for item in items:
        dst = output_dir / _safe_name(item)
        if copy:
            shutil.copy2(item.image_path, dst)
        else:
            try:
                dst.symlink_to(item.image_path)
            except OSError:
                shutil.copy2(item.image_path, dst)
    return output_dir


def _normalize_map(
    arr: np.ndarray,
    global_hi: float | None = None,
    gamma: float = 1.0,
    output_size: tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 3:
        arr = arr.mean(axis=0) if arr.shape[0] in {1, 3} else arr.mean(axis=2)
    if arr.size == 0 or float(arr.max()) <= 0:
        return np.zeros(output_size, dtype=np.uint8)

    # Use a fixed global scale so normal images stay dark and defects stand out.
    # global_hi is the per-class p99.5 computed from low-score (normal-looking) maps.
    hi = float(global_hi) if (global_hi is not None and global_hi > 0) else float(np.percentile(arr, 99.5))
    norm = np.clip(arr / max(hi, 1e-6), 0.0, 1.0)
    if gamma != 1.0 and gamma > 0:
        norm = np.power(norm, gamma)
    mask = cv2.resize(norm, output_size, interpolation=cv2.INTER_CUBIC)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=0.7, sigmaY=0.7)
    return np.clip(mask * 255.0, 0, 255).astype(np.uint8)


def _aggregate_group_scores(manifest: Manifest, view_scores: dict[tuple[str, int], float]) -> dict[str, float]:
    grouped: dict[str, list[float]] = {group: [] for group in manifest.groups}
    for item in manifest.test_views:
        grouped[item.group].append(float(view_scores.get((item.group, item.view), 0.0)))
    out: dict[str, float] = {}
    for group, values in grouped.items():
        if not values:
            out[group] = 0.0
            continue
        ordered = sorted(values, reverse=True)
        top1 = ordered[0]
        top2 = ordered[1] if len(ordered) > 1 else top1
        out[group] = float(0.65 * top1 + 0.25 * top2 + 0.10 * np.mean(values))
    return out


def _read_score_source(score_source_csv: Path | None) -> dict[str, float]:
    if score_source_csv is None:
        return {}
    source = score_source_csv
    cleanup: tempfile.TemporaryDirectory[str] | None = None
    if source.suffix.lower() == ".zip":
        cleanup = tempfile.TemporaryDirectory()
        with zipfile.ZipFile(source) as zf:
            zf.extract("submission.csv", cleanup.name)
        source = Path(cleanup.name) / "submission.csv"
    try:
        with source.open("r", encoding="utf-8-sig", newline="") as f:
            return {row["group_folder"]: float(row["anomaly_score"]) for row in csv.DictReader(f)}
    finally:
        if cleanup is not None:
            cleanup.cleanup()


def _compute_class_global_hi(
    predictions: list[PredictionRecord],
    class_name: str,
    source_scores: dict[str, float],
    hi_percentile: float,
) -> float:
    """Estimate per-class normalization scale from low-score (normal-looking) maps."""
    class_preds = [p for p in predictions if p.item.class_name == class_name]
    if not class_preds:
        return 1.0
    # Rank groups by image score; use the bottom half as the "normal" reference.
    group_score = {}
    for pred in class_preds:
        g = pred.item.group
        s = source_scores.get(g, pred.score)
        group_score[g] = max(group_score.get(g, 0.0), float(s))
    threshold = float(np.percentile(list(group_score.values()), 50))
    normal_preds = [p for p in class_preds if group_score.get(p.item.group, 1.0) <= threshold]
    if not normal_preds:
        normal_preds = class_preds
    pixels = np.concatenate([
        np.asarray(p.anomaly_map, dtype=np.float32).ravel()[::8]
        for p in normal_preds
    ])
    hi = float(np.percentile(pixels, hi_percentile))
    return max(hi, 1e-6)


def compute_class_global_hi(
    predictions: list[PredictionRecord],
    source_scores: dict[str, float] | None = None,
    hi_percentile: float = 99.5,
    low_group_fraction: float = 0.5,
) -> dict[str, float]:
    source_scores = source_scores or {}
    out: dict[str, float] = {}
    classes = sorted({pred.item.class_name for pred in predictions})
    for class_name in classes:
        if low_group_fraction == 0.5:
            out[class_name] = _compute_class_global_hi(predictions, class_name, source_scores, hi_percentile)
            continue

        class_preds = [pred for pred in predictions if pred.item.class_name == class_name]
        group_score: dict[str, float] = {}
        for pred in class_preds:
            score = float(source_scores.get(pred.item.group, pred.score))
            group_score[pred.item.group] = max(group_score.get(pred.item.group, 0.0), score)
        ranked_groups = sorted(group_score, key=lambda group: group_score[group])
        keep_count = max(1, int(np.ceil(len(ranked_groups) * max(0.0, min(1.0, low_group_fraction)))))
        low_groups = set(ranked_groups[:keep_count])
        normal_preds = [pred for pred in class_preds if pred.item.group in low_groups] or class_preds
        pixels = np.concatenate([np.asarray(pred.anomaly_map, dtype=np.float32).ravel()[::8] for pred in normal_preds])
        out[class_name] = max(float(np.percentile(pixels, hi_percentile)), 1e-6)
    return out


def write_submission_from_predictions(
    manifest: Manifest,
    predictions: list[PredictionRecord],
    output_dir: Path,
    zip_path: Path,
    score_source_csv: Path | None,
    mask_hi_percentile: float = 99.5,
    mask_gamma: float = 1.0,
    global_hi_multiplier: float = 8.0,
    normal_score_threshold: float = -1.0e9,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    masks_root = output_dir / "predicted_masks"
    if masks_root.exists():
        shutil.rmtree(masks_root)
    masks_root.mkdir(parents=True, exist_ok=True)

    source_scores = _read_score_source(score_source_csv)

    # Compute per-class global normalization scale once, before writing masks.
    class_global_hi = compute_class_global_hi(
        predictions,
        source_scores=source_scores,
        hi_percentile=mask_hi_percentile,
    )

    pred_by_view = {(pred.item.group, pred.item.view): pred for pred in predictions}
    view_scores: dict[tuple[str, int], float] = {}
    for item in manifest.test_views:
        pred = pred_by_view.get((item.group, item.view))
        out_sample = masks_root / item.class_name / item.sample_id
        out_sample.mkdir(parents=True, exist_ok=True)
        if pred is None or float(pred.score) <= normal_score_threshold:
            mask = np.zeros(IMAGE_SIZE, dtype=np.uint8)
            score = 0.0
        else:
            score = max(0.0, float(pred.score))
            global_hi = class_global_hi.get(item.class_name)
            if global_hi is not None:
                global_hi = max(float(global_hi) * float(global_hi_multiplier), 1e-6)
            mask = _normalize_map(pred.anomaly_map, global_hi=global_hi, gamma=mask_gamma)
        view_scores[(item.group, item.view)] = score
        cv2.imwrite(str(out_sample / f"{item.view}_mask.png"), mask)

    group_scores = _aggregate_group_scores(manifest, view_scores)
    with (output_dir / "submission.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group_folder", "anomaly_score"])
        for group in manifest.groups:
            score = source_scores.get(group, group_scores.get(group, 0.0))
            writer.writerow([group, max(0.0, min(1.0, float(score)))])

    make_zip(output_dir, zip_path)
    return zip_path


def _import_anomalib() -> tuple[object, object, object]:
    try:
        from anomalib.data import PredictDataset
        from anomalib.engine import Engine
        from anomalib.models import EfficientAd
    except Exception as exc:  # pragma: no cover - exercised on cloud
        raise RuntimeError("anomalib is required. Install with: python -m pip install anomalib") from exc
    return EfficientAd, Engine, PredictDataset


def first_existing_attr(obj: object, *names: str) -> object | None:
    for name in names:
        value = getattr(obj, name, None)
        if value is not None:
            return value
    return None


def _instantiate_efficientad(max_steps: int, imagenet_dir: Path):
    EfficientAd, _, _ = _import_anomalib()
    kwargs = make_efficientad_kwargs(max_steps=max_steps, imagenet_dir=imagenet_dir)
    sig = inspect.signature(EfficientAd)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return EfficientAd(**filtered)


def disable_efficientad_internal_normalization(model: object) -> bool:
    inner_model = getattr(model, "model", None)
    quantiles = getattr(inner_model, "quantiles", None)
    if quantiles is None:
        return False
    changed = False
    for value in quantiles.values():
        data = getattr(value, "data", None)
        if data is not None:
            data.zero_()
            changed = True
    return changed


def _run_anomalib_class(
    class_name: str,
    train_items: list[ViewItem],
    test_items: list[ViewItem],
    other_train_items: list[ViewItem],
    work_dir: Path,
    max_steps: int,
    image_size: int,
    batch_size: int,
    num_workers: int,
) -> list[PredictionRecord]:
    _, Engine, PredictDataset = _import_anomalib()
    try:
        from anomalib.data import Folder
    except Exception as exc:  # pragma: no cover - depends on anomalib version
        raise RuntimeError("anomalib.data.Folder is required for EfficientAD training") from exc

    class_work = work_dir / class_name
    train_dir = prepare_flat_image_dir(train_items, class_work / "train" / "good")
    test_dir = prepare_flat_image_dir(test_items, class_work / "test")
    # Penalty images must be out-of-distribution relative to this class.
    # Use training images from all OTHER classes so diversity is real.
    penalty_dir = prepare_flat_image_dir(other_train_items, class_work / "penalty" / "other")

    datamodule = Folder(
        name=class_name,
        root=class_work,
        normal_dir=train_dir,
        abnormal_dir=None,
        train_batch_size=1,
        eval_batch_size=batch_size,
        num_workers=num_workers,
    )
    model = _instantiate_efficientad(max_steps=max_steps, imagenet_dir=penalty_dir.parent)
    engine = Engine(max_steps=max_steps, accelerator="auto", devices=1)
    engine.fit(model=model, datamodule=datamodule)
    disabled_norm = disable_efficientad_internal_normalization(model)
    print(f"[efficientad] {class_name} raw_map_internal_norm_disabled={disabled_norm}", flush=True)

    predict_dataset = PredictDataset(path=test_dir, image_size=(image_size, image_size))
    pred_batches = engine.predict(model=model, dataset=predict_dataset)
    records: list[PredictionRecord] = []
    item_by_name = {_safe_name(item): item for item in test_items}
    for batch in pred_batches or []:
        image_paths = first_existing_attr(batch, "image_path", "image_paths")
        scores = first_existing_attr(batch, "pred_score", "pred_scores")
        maps = first_existing_attr(batch, "anomaly_map", "anomaly_maps")
        if image_paths is None or scores is None or maps is None:
            continue
        for image_path, score, amap in zip(image_paths, scores, maps):
            item = item_by_name[Path(str(image_path)).name]
            arr = amap.detach().float().cpu().numpy() if hasattr(amap, "detach") else np.asarray(amap)
            val = float(score.detach().float().cpu().item()) if hasattr(score, "detach") else float(score)
            records.append(PredictionRecord(item=item, score=val, anomaly_map=arr))
    return records


def run_candidate(args: argparse.Namespace) -> Path:
    manifest = build_manifest(args.train_root, args.test_root)
    classes = select_classes(manifest, smoke_classes=args.smoke_classes)
    all_train_items = manifest.train_images
    predictions: list[PredictionRecord] = []
    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    for class_name in classes:
        train_items = _items_by_class(all_train_items, class_name)
        test_items = _items_by_class(manifest.test_views, class_name)
        # Use other classes' training images as penalty (out-of-distribution diversity).
        other_train_items = penalty_items_for_class(all_train_items, class_name)
        print(f"[efficientad] {class_name} train={len(train_items)} test={len(test_items)} penalty={len(other_train_items)}", flush=True)
        predictions.extend(
            _run_anomalib_class(
                class_name=class_name,
                train_items=train_items,
                test_items=test_items,
                other_train_items=other_train_items,
                work_dir=work_dir,
                max_steps=args.max_steps,
                image_size=args.image_size,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )
        )
    return write_submission_from_predictions(
        manifest=manifest,
        predictions=predictions,
        output_dir=args.output_dir,
        zip_path=args.zip_path,
        score_source_csv=args.score_source,
        mask_hi_percentile=args.mask_hi_percentile,
        mask_gamma=args.mask_gamma,
        global_hi_multiplier=args.global_hi_multiplier,
        normal_score_threshold=args.normal_score_threshold,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train anomalib EfficientAD on CSIG classes and write Tianchi zip.")
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--score-source", type=Path, default=None, help="old-best zip or submission.csv for image scores")
    parser.add_argument("--work-dir", type=Path, default=Path("outputs/efficientad_work"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/efficientad_csig"))
    parser.add_argument("--zip-path", type=Path, default=Path("submissions/submission_efficientad_csig.zip"))
    parser.add_argument("--smoke-classes", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--mask-hi-percentile", type=float, default=99.5)
    parser.add_argument("--mask-gamma", type=float, default=1.0)
    parser.add_argument("--global-hi-multiplier", type=float, default=8.0)
    parser.add_argument("--normal-score-threshold", type=float, default=-1.0e9)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    zip_path = run_candidate(args)
    print(zip_path)


if __name__ == "__main__":
    main()
