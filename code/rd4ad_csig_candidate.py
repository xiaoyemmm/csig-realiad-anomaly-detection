"""ReverseDistillation (RD4AD) per-class anomaly detection for CSIG.

Teacher-student architecture via anomalib. Key advantage over DINOv2 PatchCore:
- Normal pixels → student reproduces teacher → anomaly map near zero
- Defect pixels → student cannot reconstruct → anomaly map high
- Maps are SPARSE by design — no need for per-image normalization tricks.

Uses image scores from old-best zip (score/mask separation pattern).
"""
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


def _safe_name(item: ViewItem) -> str:
    return f"{item.class_name}__{item.sample_id}__v{item.view}.png"


def prepare_flat_image_dir(items: list[ViewItem], output_dir: Path) -> Path:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for item in items:
        dst = output_dir / _safe_name(item)
        try:
            dst.symlink_to(item.image_path)
        except OSError:
            shutil.copy2(item.image_path, dst)
    return output_dir


def _items_by_class(items: Iterable[ViewItem], class_name: str) -> list[ViewItem]:
    return [item for item in items if item.class_name == class_name]


def select_classes(manifest: Manifest, smoke_classes: int = 0) -> list[str]:
    classes = sorted(manifest.classes)
    return classes[:smoke_classes] if smoke_classes > 0 else classes


def _read_score_source(score_source: Path | None) -> dict[str, float]:
    if score_source is None:
        return {}
    cleanup = None
    src = score_source
    if src.suffix.lower() == ".zip":
        cleanup = tempfile.TemporaryDirectory()
        with zipfile.ZipFile(src) as zf:
            zf.extract("submission.csv", cleanup.name)
        src = Path(cleanup.name) / "submission.csv"
    try:
        with src.open("r", encoding="utf-8-sig") as f:
            return {r["group_folder"]: float(r["anomaly_score"]) for r in csv.DictReader(f)}
    finally:
        if cleanup is not None:
            cleanup.cleanup()


def _normalize_map_global(
    arr: np.ndarray,
    global_hi: float,
    output_size: tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """Scale map by a fixed global percentile — safe for RD4AD because
    normal-image backgrounds are already near zero by design."""
    arr = np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 3:
        arr = arr.mean(axis=0) if arr.shape[0] in {1, 3} else arr.mean(axis=2)
    norm = np.clip(arr / max(float(global_hi), 1e-6), 0.0, 1.0)
    mask = cv2.resize(norm, output_size, interpolation=cv2.INTER_CUBIC)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=0.5, sigmaY=0.5)
    return np.clip(mask * 255.0, 0, 255).astype(np.uint8)


def _compute_global_hi(
    preds: list[PredictionRecord],
    class_name: str,
    source_scores: dict[str, float],
    percentile: float = 99.5,
) -> float:
    """Estimate global scale from the normal-looking half of test images."""
    class_preds = [p for p in preds if p.item.class_name == class_name]
    if not class_preds:
        return 1.0
    group_score = {}
    for p in class_preds:
        s = source_scores.get(p.item.group, p.score)
        group_score[p.item.group] = max(group_score.get(p.item.group, 0.0), float(s))
    thr = float(np.percentile(list(group_score.values()), 50))
    normal_preds = [p for p in class_preds if group_score.get(p.item.group, 1.0) <= thr]
    if not normal_preds:
        normal_preds = class_preds
    pixels = np.concatenate([
        np.asarray(p.anomaly_map, dtype=np.float32).ravel()[::8]
        for p in normal_preds
    ])
    return float(np.percentile(pixels, percentile))


def _aggregate_view_scores(view_scores: dict[int, float]) -> float:
    vals = sorted([view_scores.get(v, 0.0) for v in VIEWS], reverse=True)
    top1, top2 = vals[0], vals[1] if len(vals) > 1 else vals[0]
    return 0.65 * top1 + 0.25 * top2 + 0.10 * float(np.mean(vals))


def _import_anomalib(model_name: str = "rd4ad"):
    try:
        from anomalib.data import PredictDataset
        from anomalib.engine import Engine
        if model_name == "simplenet":
            from anomalib.models import SimpleNet as ModelClass
        else:
            from anomalib.models import ReverseDistillation as ModelClass
        return ModelClass, Engine, PredictDataset
    except ImportError as exc:
        raise RuntimeError("anomalib required: pip install anomalib>=1.2") from exc


def _first_attr(obj, *names):
    for name in names:
        val = getattr(obj, name, None)
        if val is not None:
            return val
    return None


def _run_rd4ad_class(
    class_name: str,
    train_items: list[ViewItem],
    test_items: list[ViewItem],
    work_dir: Path,
    max_steps: int,
    image_size: int,
    batch_size: int,
    num_workers: int,
    model_name: str = "rd4ad",
) -> list[PredictionRecord]:
    ModelClass, Engine, PredictDataset = _import_anomalib(model_name)
    try:
        from anomalib.data import Folder
    except ImportError as exc:
        raise RuntimeError("anomalib.data.Folder required") from exc

    cw = work_dir / class_name
    train_dir = prepare_flat_image_dir(train_items, cw / "train" / "good")
    test_dir = prepare_flat_image_dir(test_items, cw / "test")

    sig = inspect.signature(ModelClass)
    kwargs = {}
    if "backbone" in sig.parameters:
        kwargs["backbone"] = "wide_resnet50_2"
    if "layers" in sig.parameters:
        kwargs["layers"] = ["layer2", "layer3"] if model_name == "simplenet" else ["layer1", "layer2", "layer3"]

    model = ModelClass(**kwargs)
    datamodule = Folder(
        name=class_name,
        root=cw,
        normal_dir=train_dir,
        abnormal_dir=None,
        train_batch_size=batch_size,
        eval_batch_size=batch_size,
        num_workers=num_workers,
    )
    engine = Engine(max_steps=max_steps, accelerator="auto", devices=1)
    engine.fit(model=model, datamodule=datamodule)

    predict_ds = PredictDataset(path=test_dir, image_size=(image_size, image_size))
    batches = engine.predict(model=model, dataset=predict_ds) or []

    item_by_name = {_safe_name(item): item for item in test_items}
    records: list[PredictionRecord] = []
    for batch in batches:
        paths = _first_attr(batch, "image_path", "image_paths")
        scores = _first_attr(batch, "pred_score", "pred_scores")
        maps = _first_attr(batch, "anomaly_map", "anomaly_maps")
        if paths is None or scores is None or maps is None:
            continue
        for path, score, amap in zip(paths, scores, maps):
            item = item_by_name.get(Path(str(path)).name)
            if item is None:
                continue
            arr = amap.detach().float().cpu().numpy() if hasattr(amap, "detach") else np.asarray(amap)
            val = float(score.detach().float().cpu().item()) if hasattr(score, "detach") else float(score)
            records.append(PredictionRecord(item=item, score=val, anomaly_map=arr))
    return records


def run_candidate(args: argparse.Namespace) -> Path:
    manifest = build_manifest(args.train_root, args.test_root)
    classes = select_classes(manifest, args.smoke_classes)
    source_scores = _read_score_source(args.score_source)

    all_predictions: list[PredictionRecord] = []
    for cls in classes:
        train_items = _items_by_class(manifest.train_images, cls)
        test_items = _items_by_class(manifest.test_views, cls)
        print(f"[rd4ad] {cls} train={len(train_items)} test={len(test_items)}", flush=True)
        preds = _run_rd4ad_class(
            class_name=cls,
            train_items=train_items,
            test_items=test_items,
            work_dir=args.work_dir,
            max_steps=args.max_steps,
            image_size=args.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            model_name=args.model,
        )
        all_predictions.extend(preds)

    # Write submission
    args.output_dir.mkdir(parents=True, exist_ok=True)
    masks_root = args.output_dir / "predicted_masks"
    if masks_root.exists():
        shutil.rmtree(masks_root)
    masks_root.mkdir()

    # Per-class global normalization using normal-half baseline
    class_global_hi: dict[str, float] = {}
    for cls in {p.item.class_name for p in all_predictions}:
        class_global_hi[cls] = _compute_global_hi(all_predictions, cls, source_scores)

    pred_by_view: dict[tuple[str, int], PredictionRecord] = {
        (p.item.group, p.item.view): p for p in all_predictions
    }
    view_scores_map: dict[str, dict[int, float]] = {}
    for item in manifest.test_views:
        pred = pred_by_view.get((item.group, item.view))
        out_sample = masks_root / item.class_name / item.sample_id
        out_sample.mkdir(parents=True, exist_ok=True)
        if pred is None:
            mask = np.zeros(IMAGE_SIZE, dtype=np.uint8)
            score = 0.0
        else:
            score = max(0.0, float(pred.score))
            hi = class_global_hi.get(item.class_name, 1.0)
            mask = _normalize_map_global(pred.anomaly_map, global_hi=hi)
        view_scores_map.setdefault(item.group, {})[item.view] = score
        cv2.imwrite(str(out_sample / f"{item.view}_mask.png"), mask)

    rows = []
    for group in manifest.groups:
        img_score = source_scores.get(group)
        if img_score is None:
            img_score = _aggregate_view_scores(view_scores_map.get(group, {}))
        rows.append((group, max(0.0, min(1.0, float(img_score)))))

    csv_path = args.output_dir / "submission.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group_folder", "anomaly_score"])
        w.writerows(rows)

    make_zip(args.output_dir, args.zip_path)
    n_masks = len(list(masks_root.rglob("*_mask.png")))
    print(f"rows={len(rows)} masks={n_masks} zip={args.zip_path}", flush=True)
    return args.zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="RD4AD per-class A-board candidate for CSIG IAD.")
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--score-source", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=Path("outputs/rd4ad_work"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/rd4ad_csig"))
    parser.add_argument("--model", default="simplenet", choices=["simplenet", "rd4ad"],
                        help="anomalib model: simplenet (recommended) or rd4ad")
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--smoke-classes", type=int, default=0)
    args = parser.parse_args()
    run_candidate(args)


if __name__ == "__main__":
    main()
