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
DEFAULT_MODEL_SIZE = 224
DEFAULT_PATCH_GRID = 16
DINOV2_PATCH_SIZE = 14
MODEL_DIMS = {
    "dinov2_vits14": 384,
    "dinov2_vitb14": 768,
    "dinov2_vitl14": 1024,
}
VIEWS = range(5)
TTA_OPS = {"none", "hflip", "vflip", "rot180"}


# ---------------------------------------------------------------------------
# Feature / augmentation helpers
# ---------------------------------------------------------------------------

def parse_int_list(text: str | None) -> list[int] | None:
    if text is None or not str(text).strip():
        return None
    return [int(part.strip()) for part in str(text).split(",") if part.strip()]


def normalize_layer_indices(text: str | None):
    """Parse DINOv2 intermediate-layer CLI syntax."""
    if text is None or not str(text).strip() or str(text).strip() == "last":
        return "last"
    values = [int(part.strip()) for part in str(text).split(",") if part.strip()]
    if len(values) == 1:
        return values[0]
    return tuple(values)


def parse_float_list(text: str | None) -> list[float]:
    if text is None or not str(text).strip():
        return [1.0]
    return [float(part.strip()) for part in str(text).split(",") if part.strip()]


def parse_tta_ops(enabled: bool, text: str | None) -> list[str]:
    if not enabled:
        return ["none"]
    ops = ["none"]
    for op in (text or "hflip,rot180").split(","):
        op = op.strip()
        if not op:
            continue
        if op not in TTA_OPS:
            raise ValueError(f"unsupported TTA op: {op}")
        if op != "none" and op not in ops:
            ops.append(op)
    return ops


def model_input_size_for_scale(model_size: int, scale: float = 1.0) -> int:
    size = int(round(float(model_size) * float(scale) / DINOV2_PATCH_SIZE) * DINOV2_PATCH_SIZE)
    return max(DINOV2_PATCH_SIZE, size)


def resolve_patch_grid(value: str | int, model_size: int) -> int:
    text = str(value).strip().lower()
    if text == "auto":
        return model_input_size_for_scale(model_size, 1.0) // DINOV2_PATCH_SIZE
    grid = int(text)
    if grid <= 0:
        raise ValueError("--patch-grid must be a positive integer or 'auto'")
    return grid


def should_build_model_and_memory(load_raw_distances: bool, raw_only: bool) -> bool:
    return not (load_raw_distances and raw_only)


def should_compute_dist_stats(normalization: str, save_dist_stats: bool, raw_only: bool) -> bool:
    if raw_only:
        return False
    return save_dist_stats or normalization == "global"


def _float_tag(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def feature_cache_tag(
    model_name: str,
    model_size: int,
    patch_grid: int,
    feature_layers: list[int] | None,
    multi_scales: list[float],
) -> str:
    tag = f"{model_name}__s{model_size}__g{patch_grid}"
    if feature_layers:
        tag += "__layers" + "-".join(str(x) for x in feature_layers)
    if multi_scales != [1.0]:
        tag += "__scales" + "-".join(_float_tag(x) for x in multi_scales)
    return tag


def selection_cache_tag(method: str, coreset_proj_dim: int, coreset_buckets: int) -> str:
    if method == "random":
        return ""
    return f"__sel{method}__pd{coreset_proj_dim}__bk{coreset_buckets}"


def apply_tta_image(image: Image.Image, op: str) -> Image.Image:
    transpose = Image.Transpose
    if op == "none":
        return image
    if op == "hflip":
        return image.transpose(transpose.FLIP_LEFT_RIGHT)
    if op == "vflip":
        return image.transpose(transpose.FLIP_TOP_BOTTOM)
    if op == "rot180":
        return image.transpose(transpose.ROTATE_180)
    raise ValueError(f"unsupported TTA op: {op}")


def inverse_tta_grid(grid: np.ndarray, op: str) -> np.ndarray:
    if op == "none":
        return grid
    if op == "hflip":
        return np.fliplr(grid)
    if op == "vflip":
        return np.flipud(grid)
    if op == "rot180":
        return np.rot90(grid, 2)
    raise ValueError(f"unsupported TTA op: {op}")


# ---------------------------------------------------------------------------
# DINOv2 feature extractor
# ---------------------------------------------------------------------------

class DINOv2Extractor:
    def __init__(
        self,
        model_name: str,
        device: str,
        model_size: int,
        patch_grid: int,
        feature_layers: list[int] | None = None,
        multi_scales: list[float] | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.model_name = model_name
        self.model_size = model_size
        self.patch_grid = patch_grid
        self.feature_layers = feature_layers
        self.multi_scales = multi_scales or [1.0]
        self.feature_dim = MODEL_DIMS[model_name] * (len(feature_layers) if feature_layers else 1) * len(self.multi_scales)
        repo = os.environ.get("DINOV2_REPO", "facebookresearch/dinov2")
        source = "local" if Path(repo).exists() else "github"
        try:
            self.model = torch.hub.load(repo, model_name, source=source).to(self.device).eval()
        except Exception as exc:
            raise RuntimeError(
                "Failed to load DINOv2 through torch.hub. Ensure network is available on first run, "
                "or pre-cache facebookresearch/dinov2 under torch hub cache."
            ) from exc
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def preprocess(self, path: Path, scale: float = 1.0, tta_op: str = "none") -> torch.Tensor:
        size = model_input_size_for_scale(self.model_size, scale)
        image = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
        image = apply_tta_image(image, tta_op)
        arr = np.asarray(image).astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        return (tensor - self.mean) / self.std

    def _patch_to_grid(self, patch: torch.Tensor) -> torch.Tensor:
        side = int(math.sqrt(patch.shape[1]))
        patch = patch.reshape(1, side, side, patch.shape[-1]).permute(0, 3, 1, 2)
        patch = F.interpolate(patch, size=(self.patch_grid, self.patch_grid), mode="bilinear", align_corners=False)
        return F.normalize(patch.float(), p=2, dim=1)

    @torch.inference_mode()
    def extract(self, path: Path, tta_op: str = "none") -> np.ndarray:
        maps = []
        for scale in self.multi_scales:
            x = self.preprocess(path, scale=scale, tta_op=tta_op)
            if self.feature_layers:
                patches = self.model.get_intermediate_layers(
                    x,
                    n=self.feature_layers,
                    reshape=False,
                    return_class_token=False,
                )
            elif hasattr(self.model, "forward_features"):
                feats = self.model.forward_features(x)
                patch = feats.get("x_norm_patchtokens") if isinstance(feats, dict) else None
                if patch is None:
                    raise RuntimeError("DINOv2 model did not return x_norm_patchtokens")
                patches = (patch,)
            else:
                patches = self.model.get_intermediate_layers(x, n=1, reshape=False, return_class_token=False)
            for patch in patches:
                maps.append(self._patch_to_grid(patch))
        feat = torch.cat(maps, dim=1)
        feat = F.normalize(feat, p=2, dim=1)
        arr = feat.squeeze(0).permute(1, 2, 0).contiguous().cpu().numpy().astype(np.float32)
        return arr.reshape(self.patch_grid * self.patch_grid, -1)


# ---------------------------------------------------------------------------
# Image / distance helpers
# ---------------------------------------------------------------------------

def robust_norm(arr: np.ndarray, p_low: float = 1, p_high: float = 99.5) -> np.ndarray:
    """Per-image percentile-based normalisation (legacy / fallback)."""
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.percentile(arr, [p_low, p_high])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.uint8)
    arr = np.clip((arr - lo) / (hi - lo), 0, 1)
    return (arr * 255).astype(np.uint8)


def nearest_distance(query: np.ndarray, bank: np.ndarray, device: torch.device, chunk: int = 512) -> np.ndarray:
    bank_t = torch.from_numpy(bank.T).to(device)
    outs = []
    for start in range(0, len(query), chunk):
        q = torch.from_numpy(query[start:start + chunk]).to(device)
        sim = q @ bank_t
        dist = 2.0 - 2.0 * sim.max(dim=1).values
        outs.append(dist.detach().cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


def kcenter_greedy(features: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Small exact farthest-first k-center coreset for tests/small banks.

    For large production banks use the cheaper `rp_coreset` selector below.
    """
    features = np.asarray(features, dtype=np.float32)
    if len(features) <= n:
        return features.copy()
    rng = np.random.default_rng(seed)
    # Start from the point nearest the global centroid for stable coverage.
    centroid = features.mean(axis=0, keepdims=True)
    start = int(np.argmin(np.sum((features - centroid) ** 2, axis=1)))
    selected = [start]
    min_dist = np.sum((features - features[start]) ** 2, axis=1)
    while len(selected) < n:
        idx = int(np.argmax(min_dist))
        selected.append(idx)
        dist = np.sum((features - features[idx]) ** 2, axis=1)
        min_dist = np.minimum(min_dist, dist)
    return features[np.asarray(selected, dtype=np.int64)]


def select_memory_bank(
    features: np.ndarray,
    max_patches: int,
    method: str,
    rng: np.random.Generator,
    coreset_proj_dim: int = 16,
    coreset_buckets: int = 256,
) -> np.ndarray:
    """Select a memory bank from all normal patches.

    `random` keeps the previous behaviour. `rp_coreset` is a lightweight
    random-projection coreset approximation: it projects features to a small
    random subspace, samples evenly along multiple projection axes, and fills
    any remaining slots randomly. This is much cheaper than exact k-center but
    preserves extremes/coverage better than pure random sampling.
    """
    features = features.astype(np.float32, copy=False)
    n = len(features)
    if n <= max_patches:
        return features
    if method == "random":
        idx = rng.choice(n, size=max_patches, replace=False)
        return features[idx]
    if method == "kcenter":
        return kcenter_greedy(features, n=max_patches, seed=20260623)
    if method != "rp_coreset":
        raise ValueError(f"unsupported memory selection method: {method}")

    proj_dim = max(1, min(coreset_proj_dim, features.shape[1]))
    proj = rng.normal(size=(features.shape[1], proj_dim)).astype(np.float32)
    proj /= np.linalg.norm(proj, axis=0, keepdims=True) + 1e-8
    projected = features @ proj

    selected: list[int] = []
    seen: set[int] = set()
    per_axis = max(2, min(coreset_buckets, math.ceil(max_patches / proj_dim)))
    for axis in range(proj_dim):
        order = np.argsort(projected[:, axis], kind="mergesort")
        # Evenly sample quantiles from each random-projection axis.
        for pos in np.linspace(0, n - 1, num=min(per_axis, n), dtype=np.int64):
            idx = int(order[pos])
            if idx not in seen:
                selected.append(idx)
                seen.add(idx)
                if len(selected) >= max_patches:
                    return features[np.asarray(selected, dtype=np.int64)]

    if len(selected) < max_patches:
        remaining = np.fromiter((i for i in range(n) if i not in seen), dtype=np.int64)
        fill = rng.choice(remaining, size=max_patches - len(selected), replace=False)
        selected.extend(int(i) for i in fill)
    elif len(selected) > max_patches:
        selected = list(rng.choice(np.asarray(selected), size=max_patches, replace=False))
    return features[np.asarray(selected, dtype=np.int64)]


# ---------------------------------------------------------------------------
# File-system helpers
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Distance statistics (per-class per-view self-distance percentiles)
# ---------------------------------------------------------------------------

def compute_dist_stats(
    bank: np.ndarray,
    device: torch.device,
    max_samples: int = 2000,
    chunk: int = 512,
) -> dict:
    """Compute leave-one-out self-distance stats for a per-class/view bank.

    A query patch must match a *different* training patch. This avoids the
    degenerate p99≈0 produced by matching every memory vector to itself, and
    gives a usable global heatmap scale for normal-patch distances.
    """
    bank = bank.astype(np.float32, copy=False)
    n = len(bank)
    if n <= 1:
        return {"p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "p99_5": 0.0, "mean": 0.0, "n": n}
    n_sample = min(max_samples, n)
    rng = np.random.default_rng(42)
    idx = rng.choice(n, size=n_sample, replace=False)
    bank_t = torch.from_numpy(bank.T).to(device)
    outs = []
    for start in range(0, n_sample, chunk):
        batch_idx = idx[start:start + chunk]
        q = torch.from_numpy(bank[batch_idx]).to(device)
        sim = q @ bank_t
        # Exclude the exact memory-bank element used as the query.
        row = torch.arange(len(batch_idx), device=device)
        col = torch.from_numpy(batch_idx).to(device)
        sim[row, col] = -float("inf")
        dist = 2.0 - 2.0 * sim.max(dim=1).values
        outs.append(dist.detach().cpu().numpy())
    dist = np.concatenate(outs, axis=0).astype(np.float32)
    return {
        "p50": float(np.percentile(dist, 50)),
        "p90": float(np.percentile(dist, 90)),
        "p95": float(np.percentile(dist, 95)),
        "p99": float(np.percentile(dist, 99)),
        "p99_5": float(np.percentile(dist, 99.5)),
        "mean": float(dist.mean()),
        "n": n,
    }


# ---------------------------------------------------------------------------
# Memory bank construction (+ optional dist_stats)
# ---------------------------------------------------------------------------

def build_memory(
    train_root: Path,
    extractor: DINOv2Extractor,
    output_dir: Path,
    max_patches_per_view: int,
    limit_classes: int | None,
    limit_train_samples: int | None,
    save_dist_stats: bool = False,
    memory_dir: Path | None = None,
    memory_selection: str = "random",
    coreset_proj_dim: int = 16,
    coreset_buckets: int = 256,
) -> tuple[dict[str, dict[int, np.ndarray]], dict]:
    if memory_dir is None:
        memory_dir = output_dir / "memory"
    memory_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260614)
    memory: dict[str, dict[int, np.ndarray]] = {}
    dist_stats: dict = {}
    for class_dir, samples in tqdm(list(iter_sample_dirs(train_root, limit_classes, limit_train_samples)), desc="build dinov2 memory"):
        memory[class_dir.name] = {}
        for view in VIEWS:
            cache_tag = feature_cache_tag(
                extractor.model_name,
                extractor.model_size,
                extractor.patch_grid,
                extractor.feature_layers,
                extractor.multi_scales,
            ) + selection_cache_tag(memory_selection, coreset_proj_dim, coreset_buckets)
            cache = memory_dir / (
                f"{class_dir.name}__{view}__{cache_tag}"
                f"__n{limit_train_samples or 'all'}__m{max_patches_per_view}.npy"
            )
            if cache.exists():
                bank = np.load(cache).astype(np.float32)
                memory[class_dir.name][view] = bank
            else:
                patches = []
                for sample_dir in samples:
                    image_path = sample_dir / f"{view}.png"
                    if image_path.exists():
                        patches.append(extractor.extract(image_path))
                if not patches:
                    memory[class_dir.name][view] = np.zeros((1, extractor.feature_dim), dtype=np.float32)
                    continue
                bank = np.concatenate(patches, axis=0)
                bank = select_memory_bank(
                    bank,
                    max_patches=max_patches_per_view,
                    method=memory_selection,
                    rng=rng,
                    coreset_proj_dim=coreset_proj_dim,
                    coreset_buckets=coreset_buckets,
                ).astype(np.float32)
                np.save(cache, bank)
                memory[class_dir.name][view] = bank

            if save_dist_stats:
                key = f"{class_dir.name}__{view}"
                dist_stats[key] = compute_dist_stats(
                    memory[class_dir.name][view], extractor.device, max_samples=2000
                )

    if save_dist_stats and dist_stats:
        stats_path = output_dir / "dist_stats.json"
        stats_path.write_text(json.dumps(dist_stats, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved dist_stats to {stats_path} ({len(dist_stats)} entries)")

    return memory, dist_stats


# ---------------------------------------------------------------------------
# Heatmap generation (legacy per-image OR global scaling)
# ---------------------------------------------------------------------------

def make_heatmap(
    dist: np.ndarray,
    patch_grid: int,
    image_size: int,
    patch_blur: float,
    output_blur: float,
    global_scale: float | None = None,
    global_lo: float | None = None,
) -> np.ndarray:
    """Convert a flat patch-distance array into a uint8 anomaly heatmap.

    When *global_scale* is provided, heatmap values are normalised globally:
        heat_uint8 = clip((heat - global_lo) / global_scale * 255, 0, 255)
    Otherwise the legacy per-image percentile-based normalisation is used.
    """
    heat = dist.reshape(patch_grid, patch_grid)
    if patch_blur > 0:
        heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=patch_blur, sigmaY=patch_blur)
    heat = cv2.resize(heat, (image_size, image_size), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    heat = np.nan_to_num(heat, nan=0.0, posinf=0.0, neginf=0.0)

    if global_scale is not None and global_scale > 0:
        lo = global_lo if (global_lo is not None and global_lo > 0) else 0.0
        # Subtract the normal-distance baseline AND shrink the denominator by the
        # same amount, so raising `lo` darkens normal masks without compressing
        # the defect contrast (defects still reach 255 at heat == global_scale).
        denom = max(global_scale - lo, 1e-6)
        heat_u8 = np.clip((heat - lo) / denom * 255.0, 0.0, 255.0).astype(np.uint8)
    else:
        heat_u8 = robust_norm(heat)

    if output_blur > 0:
        heat_u8 = cv2.GaussianBlur(heat_u8, (0, 0), sigmaX=output_blur, sigmaY=output_blur)
    return heat_u8


def make_heatmap_global(
    dist: np.ndarray,
    patch_grid: int,
    image_size: int,
    clip_max: float,
    patch_blur: float,
    output_blur: float,
) -> np.ndarray:
    """Explicit global-scale heatmap helper kept for tests and quick experiments."""
    return make_heatmap(
        dist,
        patch_grid=patch_grid,
        image_size=image_size,
        patch_blur=patch_blur,
        output_blur=output_blur,
        global_scale=clip_max,
        global_lo=0.0,
    )


def resolve_heatmap_scale(
    class_name: str,
    view: int,
    dist_stats: dict,
    normalization: str,
    scale_multiplier: float,
    baseline_blend: float,
) -> tuple[float | None, float | None]:
    """Resolve per-class/view heatmap scaling.

    The A-board path should use one fixed scale per class/view so normal
    images are allowed to stay dark. The legacy per-image path is retained only
    for explicit ablations.
    """
    if normalization == "per_image":
        return None, None
    if normalization != "global":
        raise ValueError(f"unsupported heatmap normalization: {normalization}")

    stats_key = f"{class_name}__{view}"
    stats = dist_stats.get(stats_key)
    if not stats:
        raise ValueError(f"missing dist_stats for {stats_key}; use --save-dist-stats or --dist-stats-file")

    p_high = stats.get("p99_5") or stats.get("p99") or 0.0
    if p_high <= 0:
        raise ValueError(f"invalid dist_stats for {stats_key}: p99_5/p99 must be > 0")

    b = max(0.0, min(1.0, float(baseline_blend)))
    p50 = float(stats.get("p50", 0.0))
    p90 = float(stats.get("p90", p50))
    global_scale = float(p_high) * float(scale_multiplier)
    global_lo = (1.0 - b) * p50 + b * p90
    return global_scale, global_lo


def transform_score(raw_score: float, scale: float, mode: str = "exp") -> float:
    """Transform raw PatchCore score into the CSV anomaly_score value."""
    raw_score = float(raw_score)
    if mode == "none":
        return raw_score
    if mode == "exp":
        return 1.0 - math.exp(-max(raw_score, 0.0) / scale)
    raise ValueError(f"unsupported score transform mode: {mode}")


# ---------------------------------------------------------------------------
# Score helpers
# ---------------------------------------------------------------------------

def image_score_from_dist(dist: np.ndarray, p_high: float, max_weight: float) -> float:
    percentile_score = float(np.percentile(dist, p_high))
    max_score = float(dist.max())
    return (1.0 - max_weight) * percentile_score + max_weight * max_score


def aggregate_view_scores(view_scores: list[float], top1_weight: float, top2_weight: float) -> float:
    sorted_scores = sorted(view_scores, reverse=True)
    mean_weight = max(0.0, 1.0 - top1_weight - top2_weight)
    return top1_weight * sorted_scores[0] + top2_weight * sorted_scores[1] + mean_weight * float(np.mean(view_scores))


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> Path:
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    torch.set_num_threads(args.threads)
    args.patch_grid = resolve_patch_grid(args.patch_grid, args.model_size)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    masks_root = output_dir / "predicted_masks"
    masks_root.mkdir(parents=True, exist_ok=True)

    class_weights = {str(key): float(value) for key, value in parse_json_mapping(args.class_weights).items()}
    view_weights = {int(key): float(value) for key, value in parse_json_mapping(args.view_weights).items()}

    feature_layers = parse_int_list(args.feature_layers)
    multi_scales = parse_float_list(args.multi_scales)
    tta_ops = parse_tta_ops(args.tta, args.tta_ops)

    build_model = should_build_model_and_memory(args.load_raw_distances, args.raw_only)
    if args.raw_only and args.save_dist_stats:
        raise ValueError("--raw-only cannot compute --save-dist-stats; pass --dist-stats-file instead")
    compute_stats = should_compute_dist_stats(
        args.heatmap_normalization,
        save_dist_stats=args.save_dist_stats,
        raw_only=args.raw_only,
    )
    if args.heatmap_normalization == "global" and args.raw_only and not args.dist_stats_file:
        raise ValueError("--raw-only with global heatmap normalization requires --dist-stats-file")
    extractor: DINOv2Extractor | None = None
    memory: dict[str, dict[int, np.ndarray]] = {}
    dist_stats: dict = {}
    if build_model:
        extractor = DINOv2Extractor(
            args.model,
            device,
            args.model_size,
            args.patch_grid,
            feature_layers=feature_layers,
            multi_scales=multi_scales,
        )
        memory, dist_stats = build_memory(
            args.train_root,
            extractor,
            output_dir,
            args.max_patches_per_view,
            args.limit_classes,
            args.limit_train_samples,
            save_dist_stats=compute_stats,
            memory_dir=args.memory_dir,
            memory_selection=args.memory_selection,
            coreset_proj_dim=args.coreset_proj_dim,
            coreset_buckets=args.coreset_buckets,
        )
    elif compute_stats:
        raise ValueError("--raw-only cannot compute --save-dist-stats; pass --dist-stats-file instead")

    # Optionally load external dist_stats
    if args.dist_stats_file:
        loaded = json.loads(Path(args.dist_stats_file).read_text(encoding="utf-8"))
        dist_stats.update(loaded)
        print(f"Loaded dist_stats from {args.dist_stats_file} ({len(loaded)} entries)")

    # Raw-distance cache directories
    raw_dist_dir: Path | None = None
    if args.save_raw_distances or args.load_raw_distances:
        raw_dist_dir = args.raw_distances_dir or (output_dir / "raw_distances")
        raw_dist_dir.mkdir(parents=True, exist_ok=True)

    rows: list[tuple[str, float]] = []
    debug: list[dict] = []
    test_items = list(iter_sample_dirs(args.test_root, args.limit_classes, args.limit_test_samples))

    for class_dir, samples in tqdm(test_items, desc="predict dinov2 patchcore"):
        for sample_dir in samples:
            group = f"{class_dir.name}/{sample_dir.name}"
            out_sample = masks_root / class_dir.name / sample_dir.name
            out_sample.mkdir(parents=True, exist_ok=True)
            view_scores: list[float] = []
            for view in VIEWS:
                image_path = sample_dir / f"{view}.png"
                if not image_path.exists() or (build_model and class_dir.name not in memory):
                    heat = np.zeros((args.image_size, args.image_size), dtype=np.uint8)
                    score = 0.0
                else:
                    # ----  global-scaling parameters for this class/view ----
                    global_scale, global_lo = resolve_heatmap_scale(
                        class_dir.name,
                        view,
                        dist_stats,
                        normalization=args.heatmap_normalization,
                        scale_multiplier=args.global_heatmap_scale,
                        baseline_blend=args.global_heatmap_baseline,
                    )

                    # ----  load or compute patch distances ----
                    raw_cache: Path | None = None
                    if raw_dist_dir and args.load_raw_distances:
                        raw_cache = raw_dist_dir / class_dir.name / sample_dir.name / f"{view}_dist.npy"

                    if raw_cache and raw_cache.exists():
                        dist = np.load(raw_cache).astype(np.float32)
                    else:
                        if not build_model or extractor is None:
                            raise FileNotFoundError(
                                f"missing raw distance cache for --raw-only: {raw_cache}; "
                                "download raw_distances/ from the GPU run or rerun without --raw-only"
                            )
                        bank = memory[class_dir.name][view]
                        if len(tta_ops) == 1:
                            query = extractor.extract(image_path, tta_op="none")
                            dist = nearest_distance(query, bank, extractor.device, args.distance_chunk)
                        else:
                            aligned = []
                            for op in tta_ops:
                                query = extractor.extract(image_path, tta_op=op)
                                op_dist = nearest_distance(query, bank, extractor.device, args.distance_chunk)
                                op_grid = op_dist.reshape(args.patch_grid, args.patch_grid)
                                aligned.append(inverse_tta_grid(op_grid, op).reshape(-1))
                            dist = np.mean(np.stack(aligned, axis=0), axis=0).astype(np.float32)
                        if raw_dist_dir and args.save_raw_distances:
                            cache_path = raw_dist_dir / class_dir.name / sample_dir.name
                            cache_path.mkdir(parents=True, exist_ok=True)
                            np.save(cache_path / f"{view}_dist.npy", dist.astype(np.float32))

                    heat = make_heatmap(
                        dist,
                        args.patch_grid,
                        args.image_size,
                        args.patch_blur,
                        args.output_blur,
                        global_scale=global_scale,
                        global_lo=global_lo,
                    )
                    weight = view_weights.get(view, 1.0)
                    if weight != 1.0:
                        heat = np.clip(heat.astype(np.float32) * weight, 0, 255).astype(np.uint8)
                    score = image_score_from_dist(dist, args.score_percentile, args.max_score_weight) * weight

                cv2.imwrite(str(out_sample / f"{view}_mask.png"), heat)
                view_scores.append(score)

            raw = aggregate_view_scores(view_scores, args.top1_weight, args.top2_weight)
            raw *= class_weights.get(class_dir.name, 1.0)
            prob = transform_score(raw, scale=args.score_scale, mode=args.score_transform)
            rows.append((group, prob))
            debug.append({"group_folder": group, "raw_score": raw, "anomaly_score": prob, "view_scores": view_scores})

    # ----  write output ----
    csv_path = output_dir / "submission.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group_folder", "anomaly_score"])
        writer.writerows(rows)
    (output_dir / "debug_scores.json").write_text(
        json.dumps(debug[:300], ensure_ascii=False, indent=2), encoding="utf-8"
    )

    zip_path = args.zip_path
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(csv_path, "submission.csv")
        for mask_path in sorted(masks_root.rglob("*_mask.png")):
            z.write(mask_path, mask_path.relative_to(output_dir).as_posix())

    print(zip_path)
    print(
        f"device={device} model={args.model} samples={len(rows)} "
        f"masks={len(list(masks_root.rglob('*_mask.png')))} bytes={zip_path.stat().st_size}"
    )
    return zip_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="DINOv2 PatchCore-style candidate for CSIG IAD.")
    # data
    parser.add_argument("--train-root", type=Path, default=Path("D:/tianchi_csig_iad/data/extracted/Train/Train"))
    parser.add_argument("--test-root", type=Path, default=Path("D:/tianchi_csig_iad/data/extracted/Test_A/Test_A"))
    parser.add_argument("--output-dir", type=Path, default=Path("D:/tianchi_csig_iad/outputs/dinov2_patchcore"))
    parser.add_argument("--zip-path", type=Path, default=Path("D:/tianchi_csig_iad/submissions/submission_dinov2_patchcore.zip"))
    # model
    parser.add_argument("--model", default="dinov2_vits14", choices=["dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--feature-layers", default=None,
        help="comma-separated DINOv2 block indices for multi-layer features, e.g. '5,11'; default uses final x_norm_patchtokens",
    )
    parser.add_argument(
        "--multi-scales", default="1.0",
        help="comma-separated image-size multipliers for multi-scale features, e.g. '0.75,1.0'",
    )
    # resolution
    parser.add_argument("--model-size", type=int, default=DEFAULT_MODEL_SIZE)
    parser.add_argument(
        "--patch-grid",
        default=str(DEFAULT_PATCH_GRID),
        help="output patch-distance grid. Use 'auto' to keep the native ViT/14 grid for --model-size, e.g. 768 -> 55",
    )
    parser.add_argument("--image-size", type=int, default=OUTPUT_IMAGE_SIZE)
    # memory bank
    parser.add_argument("--max-patches-per-view", type=int, default=4096)
    parser.add_argument("--distance-chunk", type=int, default=512)
    parser.add_argument(
        "--memory-selection", choices=["random", "rp_coreset", "kcenter"], default="random",
        help="memory-bank patch selection method; rp_coreset is a lightweight random-projection coreset; kcenter is exact but slow",
    )
    parser.add_argument("--coreset-proj-dim", type=int, default=16)
    parser.add_argument("--coreset-buckets", type=int, default=256)
    # scores
    parser.add_argument("--score-scale", type=float, default=0.5)
    parser.add_argument("--score-transform", choices=["exp", "none"], default="exp", help="CSV score transform: exp keeps legacy 1-exp(-raw/scale); none writes raw scores")
    parser.add_argument("--score-percentile", type=float, default=99.0)
    parser.add_argument("--max-score-weight", type=float, default=0.3)
    parser.add_argument("--top1-weight", type=float, default=0.60)
    parser.add_argument("--top2-weight", type=float, default=0.25)
    # post-processing
    parser.add_argument("--patch-blur", type=float, default=0.8)
    parser.add_argument("--output-blur", type=float, default=2.0)
    # optional weights
    parser.add_argument("--class-weights", type=Path, default=None)
    parser.add_argument("--view-weights", type=Path, default=None)
    # smoke-test limits
    parser.add_argument("--limit-classes", type=int, default=None)
    parser.add_argument("--limit-train-samples", type=int, default=None)
    parser.add_argument("--limit-test-samples", type=int, default=None)
    # ----  NEW: dist_stats + global heatmap scaling ----
    parser.add_argument(
        "--memory-dir", type=Path, default=None,
        help="directory to load/save memory bank .npy files (default: <output-dir>/memory)",
    )
    parser.add_argument(
        "--save-dist-stats", action="store_true",
        help="compute and save dist_stats.json during build_memory (per-class/view self-distance p99 etc.)",
    )
    parser.add_argument(
        "--dist-stats-file", type=Path, default=None,
        help="load external dist_stats.json (overrides auto-saved entries for matching keys)",
    )
    parser.add_argument(
        "--global-heatmap-scale", type=float, default=1.5,
        help="multiplier on p99_5 for global heatmap normalisation (e.g. 1.0 = p99_5 -> 255)",
    )
    parser.add_argument(
        "--heatmap-normalization",
        choices=["global", "per_image"],
        default="global",
        help="heatmap normalisation mode. global uses per-class/view dist_stats and keeps normal masks dark; "
             "per_image is the legacy percentile fallback for ablations only.",
    )
    parser.add_argument(
        "--global-heatmap-baseline", type=float, default=0.5,
        help="baseline-subtraction blend in [0,1] for global heatmap: 0.0 subtracts p50, "
             "1.0 subtracts p90. Default 0.5 widens tight class/view windows to reduce false positives.",
    )
    # ----  NEW: raw distance caching ----
    parser.add_argument(
        "--save-raw-distances", action="store_true",
        help="save raw float32 distance .npy files for each test sample/view",
    )
    parser.add_argument(
        "--load-raw-distances", action="store_true",
        help="load raw distance .npy files instead of recomputing features (skips DINOv2 forward)",
    )
    parser.add_argument(
        "--raw-distances-dir", type=Path, default=None,
        help="directory for raw distance .npy files (default: <output-dir>/raw_distances)",
    )
    parser.add_argument(
        "--raw-only", action="store_true",
        help="with --load-raw-distances, skip DINOv2 model loading and memory-bank loading; requires every raw distance cache file to exist",
    )
    # ----  NEW: TTA ----
    parser.add_argument("--tta", action="store_true", help="enable test-time augmentation and average aligned patch distances")
    parser.add_argument(
        "--tta-ops", default="hflip,rot180",
        help="comma-separated TTA ops from {hflip,vflip,rot180}; 'none' is always included automatically when --tta is set",
    )

    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
