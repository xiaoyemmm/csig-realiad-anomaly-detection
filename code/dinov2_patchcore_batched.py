from __future__ import annotations

import argparse
import csv
import json
import math
import os
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

OUTPUT_IMAGE_SIZE = 448
DEFAULT_MODEL_SIZE = 448
DEFAULT_PATCH_GRID = 32
MODEL_DIMS = {
    "dinov2_vits14": 384,
    "dinov2_vitb14": 768,
    "dinov2_vitl14": 1024,
}
VIEWS = range(5)


class DINOv2BatchExtractor:
    def __init__(self, model_name: str, device: str, model_size: int, patch_grid: int, amp: bool) -> None:
        self.device = torch.device(device)
        self.model_name = model_name
        self.model_size = model_size
        self.patch_grid = patch_grid
        self.amp = amp and self.device.type == "cuda"
        repo = os.environ.get("DINOV2_REPO", "facebookresearch/dinov2")
        source = "local" if Path(repo).exists() else "github"
        self.model = torch.hub.load(repo, model_name, source=source).to(self.device).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def preprocess_many(self, paths: list[Path]) -> torch.Tensor:
        arrays = []
        for path in paths:
            image = Image.open(path).convert("RGB").resize((self.model_size, self.model_size), Image.BICUBIC)
            arrays.append(np.asarray(image, dtype=np.float32) / 255.0)
        batch = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).to(self.device, non_blocking=True)
        return (batch - self.mean) / self.std

    @torch.inference_mode()
    def extract_many(self, paths: list[Path]) -> np.ndarray:
        x = self.preprocess_many(paths)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.amp):
            if hasattr(self.model, "forward_features"):
                feats = self.model.forward_features(x)
                patch = feats.get("x_norm_patchtokens") if isinstance(feats, dict) else None
                if patch is None:
                    raise RuntimeError("DINOv2 model did not return x_norm_patchtokens")
            else:
                out = self.model.get_intermediate_layers(x, n=1, reshape=False, return_class_token=False)
                patch = out[0]
            side = int(math.sqrt(patch.shape[1]))
            patch = patch.reshape(patch.shape[0], side, side, patch.shape[-1]).permute(0, 3, 1, 2)
            patch = F.interpolate(patch, size=(self.patch_grid, self.patch_grid), mode="bilinear", align_corners=False)
            patch = F.normalize(patch.float(), p=2, dim=1)
        arr = patch.permute(0, 2, 3, 1).contiguous().cpu().numpy().astype(np.float32)
        return arr.reshape(len(paths), self.patch_grid * self.patch_grid, -1)


def batched(items: list, batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def robust_norm(arr: np.ndarray, p_low: float = 1, p_high: float = 99.5) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.percentile(arr, [p_low, p_high])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.uint8)
    arr = np.clip((arr - lo) / (hi - lo), 0, 1)
    return (arr * 255).astype(np.uint8)


def iter_sample_dirs(root: Path, limit_classes: int | None = None, limit_samples: int | None = None):
    class_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    if limit_classes is not None:
        class_dirs = class_dirs[:limit_classes]
    for class_dir in class_dirs:
        samples = sorted(p for p in class_dir.iterdir() if p.is_dir())
        if limit_samples is not None:
            samples = samples[:limit_samples]
        yield class_dir, samples


def parse_json_mapping(path: Path | None) -> dict:
    if path is None:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def build_memory(
    train_root: Path,
    extractor: DINOv2BatchExtractor,
    output_dir: Path,
    max_patches_per_view: int,
    batch_size: int,
    limit_classes: int | None,
    limit_train_samples: int | None,
) -> dict[str, dict[int, np.ndarray]]:
    memory_dir = output_dir / "memory"
    memory_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260622)
    memory: dict[str, dict[int, np.ndarray]] = {}
    class_items = list(iter_sample_dirs(train_root, limit_classes, limit_train_samples))
    for class_dir, samples in tqdm(class_items, desc="build batched dinov2 memory"):
        memory[class_dir.name] = {}
        for view in VIEWS:
            cache = memory_dir / (
                f"{class_dir.name}__{view}__{extractor.model_name}"
                f"__s{extractor.model_size}__g{extractor.patch_grid}"
                f"__n{limit_train_samples or 'all'}__m{max_patches_per_view}__batched.npy"
            )
            if cache.exists():
                memory[class_dir.name][view] = np.load(cache)
                continue
            paths = [sample_dir / f"{view}.png" for sample_dir in samples if (sample_dir / f"{view}.png").exists()]
            if not paths:
                memory[class_dir.name][view] = np.zeros((1, MODEL_DIMS[extractor.model_name]), dtype=np.float32)
                continue
            chunks = []
            for chunk in batched(paths, batch_size):
                chunks.append(extractor.extract_many(chunk).reshape(-1, MODEL_DIMS[extractor.model_name]))
            all_patches = np.concatenate(chunks, axis=0)
            if len(all_patches) > max_patches_per_view:
                idx = rng.choice(len(all_patches), size=max_patches_per_view, replace=False)
                all_patches = all_patches[idx]
            all_patches = all_patches.astype(np.float32)
            np.save(cache, all_patches)
            memory[class_dir.name][view] = all_patches
    return memory


def make_heatmap(dist: np.ndarray, patch_grid: int, image_size: int, patch_blur: float, output_blur: float) -> np.ndarray:
    heat = dist.reshape(patch_grid, patch_grid)
    if patch_blur > 0:
        heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=patch_blur, sigmaY=patch_blur)
    heat = cv2.resize(heat, (image_size, image_size), interpolation=cv2.INTER_CUBIC)
    heat_u8 = robust_norm(heat)
    if output_blur > 0:
        heat_u8 = cv2.GaussianBlur(heat_u8, (0, 0), sigmaX=output_blur, sigmaY=output_blur)
    return heat_u8


def image_score_from_dist(dist: np.ndarray, p_high: float, max_weight: float, topk_frac: float) -> float:
    percentile_score = float(np.percentile(dist, p_high))
    max_score = float(dist.max())
    if topk_frac > 0:
        k = max(1, int(round(len(dist) * topk_frac)))
        topk_score = float(np.partition(dist, -k)[-k:].mean())
    else:
        topk_score = percentile_score
    return 0.50 * percentile_score + max_weight * max_score + max(0.0, 0.50 - max_weight) * topk_score


def aggregate_view_scores(view_scores: list[float], top1_weight: float, top2_weight: float) -> float:
    sorted_scores = sorted(view_scores, reverse=True)
    mean_weight = max(0.0, 1.0 - top1_weight - top2_weight)
    return top1_weight * sorted_scores[0] + top2_weight * sorted_scores[1] + mean_weight * float(np.mean(view_scores))


def nearest_distance_many(query: np.ndarray, bank_t: torch.Tensor, device: torch.device, chunk: int) -> np.ndarray:
    batch, patches, _dim = query.shape
    flat = query.reshape(batch * patches, -1)
    outs = []
    for start in range(0, len(flat), chunk):
        q = torch.from_numpy(flat[start:start + chunk]).to(device, non_blocking=True)
        sim = q @ bank_t
        dist = 2.0 - 2.0 * sim.max(dim=1).values
        outs.append(dist.detach().cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32).reshape(batch, patches)


def run(args: argparse.Namespace) -> Path:
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    torch.set_num_threads(args.threads)
    if torch.cuda.is_available() and device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    masks_root = output_dir / "predicted_masks"
    masks_root.mkdir(parents=True, exist_ok=True)

    class_weights = {str(key): float(value) for key, value in parse_json_mapping(args.class_weights).items()}
    view_weights = {int(key): float(value) for key, value in parse_json_mapping(args.view_weights).items()}

    extractor = DINOv2BatchExtractor(args.model, device, args.model_size, args.patch_grid, args.amp)
    memory = build_memory(
        args.train_root,
        extractor,
        output_dir,
        args.max_patches_per_view,
        args.batch_size,
        args.limit_classes,
        args.limit_train_samples,
    )

    rows_by_group: dict[str, float] = {}
    view_scores_by_group: dict[str, list[float]] = {}
    debug = []
    test_items = list(iter_sample_dirs(args.test_root, args.limit_classes, args.limit_test_samples))
    for class_dir, samples in tqdm(test_items, desc="predict batched dinov2 patchcore"):
        if class_dir.name not in memory:
            continue
        for sample_dir in samples:
            out_sample = masks_root / class_dir.name / sample_dir.name
            out_sample.mkdir(parents=True, exist_ok=True)
            view_scores_by_group[f"{class_dir.name}/{sample_dir.name}"] = [0.0 for _ in VIEWS]
        for view in VIEWS:
            items = [(sample_dir, sample_dir / f"{view}.png") for sample_dir in samples if (sample_dir / f"{view}.png").exists()]
            if not items:
                continue
            bank = memory[class_dir.name][view]
            bank_t = torch.from_numpy(bank.T).to(extractor.device, non_blocking=True)
            for chunk in batched(items, args.batch_size):
                sample_dirs = [item[0] for item in chunk]
                paths = [item[1] for item in chunk]
                queries = extractor.extract_many(paths)
                dists = nearest_distance_many(queries, bank_t, extractor.device, args.distance_chunk)
                for sample_dir, dist in zip(sample_dirs, dists):
                    group = f"{class_dir.name}/{sample_dir.name}"
                    heat = make_heatmap(dist, args.patch_grid, args.image_size, args.patch_blur, args.output_blur)
                    weight = view_weights.get(view, 1.0)
                    if weight != 1.0:
                        heat = np.clip(heat.astype(np.float32) * weight, 0, 255).astype(np.uint8)
                    out_sample = masks_root / class_dir.name / sample_dir.name
                    cv2.imwrite(str(out_sample / f"{view}_mask.png"), heat)
                    score = image_score_from_dist(dist, args.score_percentile, args.max_score_weight, args.topk_frac) * weight
                    view_scores_by_group[group][view] = score
            del bank_t
            if extractor.device.type == "cuda":
                torch.cuda.empty_cache()

    rows: list[tuple[str, float]] = []
    for group in sorted(view_scores_by_group):
        view_scores = view_scores_by_group[group]
        cls = group.split("/", 1)[0]
        raw = aggregate_view_scores(view_scores, args.top1_weight, args.top2_weight)
        raw *= class_weights.get(cls, 1.0)
        prob = 1.0 - math.exp(-max(raw, 0.0) / args.score_scale)
        rows_by_group[group] = prob
        rows.append((group, prob))
        if len(debug) < 300:
            debug.append({"group_folder": group, "raw_score": raw, "anomaly_score": prob, "view_scores": view_scores})

    csv_path = output_dir / "submission.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group_folder", "anomaly_score"])
        writer.writerows(rows)
    (output_dir / "debug_scores.json").write_text(json.dumps(debug, ensure_ascii=False, indent=2), encoding="utf-8")

    zip_path = args.zip_path
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(csv_path, "submission.csv")
        for mask_path in sorted(masks_root.rglob("*_mask.png")):
            z.write(mask_path, mask_path.relative_to(output_dir).as_posix())
    print(zip_path)
    print(f"device={device} model={args.model} batch_size={args.batch_size} samples={len(rows)} masks={len(list(masks_root.rglob('*_mask.png')))} bytes={zip_path.stat().st_size}")
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Batched DINOv2 PatchCore-style candidate for CSIG IAD.")
    parser.add_argument("--train-root", type=Path, default=Path("D:/tianchi_csig_iad/data/extracted/Train/Train"))
    parser.add_argument("--test-root", type=Path, default=Path("D:/tianchi_csig_iad/data/extracted/Test_A/Test_A"))
    parser.add_argument("--output-dir", type=Path, default=Path("D:/tianchi_csig_iad/outputs/dinov2_patchcore_batched"))
    parser.add_argument("--zip-path", type=Path, default=Path("D:/tianchi_csig_iad/submissions/submission_dinov2_patchcore_batched.zip"))
    parser.add_argument("--model", default="dinov2_vitb14", choices=["dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--amp", action="store_true", help="use CUDA autocast for DINO forward")
    parser.add_argument("--model-size", type=int, default=DEFAULT_MODEL_SIZE)
    parser.add_argument("--patch-grid", type=int, default=DEFAULT_PATCH_GRID)
    parser.add_argument("--image-size", type=int, default=OUTPUT_IMAGE_SIZE)
    parser.add_argument("--max-patches-per-view", type=int, default=16384)
    parser.add_argument("--distance-chunk", type=int, default=4096)
    parser.add_argument("--score-scale", type=float, default=0.5)
    parser.add_argument("--score-percentile", type=float, default=99.5)
    parser.add_argument("--max-score-weight", type=float, default=0.30)
    parser.add_argument("--topk-frac", type=float, default=0.02)
    parser.add_argument("--top1-weight", type=float, default=0.75)
    parser.add_argument("--top2-weight", type=float, default=0.18)
    parser.add_argument("--patch-blur", type=float, default=0.4)
    parser.add_argument("--output-blur", type=float, default=1.2)
    parser.add_argument("--class-weights", type=Path, default=None)
    parser.add_argument("--view-weights", type=Path, default=None)
    parser.add_argument("--limit-classes", type=int, default=None)
    parser.add_argument("--limit-train-samples", type=int, default=None)
    parser.add_argument("--limit-test-samples", type=int, default=None)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
