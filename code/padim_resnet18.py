from __future__ import annotations

import argparse
import csv
import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models
from tqdm import tqdm

IMAGE_SIZE = (448, 448)
MODEL_SIZE = 224
VIEWS = range(5)
EPS = 1e-3


@dataclass
class PaDiMStats:
    mean: np.ndarray          # C,H,W
    inv_cov: np.ndarray       # H,W,C,C
    gray_template: np.ndarray # 448,448


def read_gray_448(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    if img.shape != IMAGE_SIZE:
        img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return img.astype(np.float32)


def robust_norm(arr: np.ndarray, p_low: float = 1, p_high: float = 99) -> np.ndarray:
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.percentile(arr, [p_low, p_high])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.uint8)
    out = np.clip((arr - lo) / (hi - lo), 0, 1)
    return (out * 255).astype(np.uint8)


def postprocess_mask(mask: np.ndarray) -> np.ndarray:
    # Smooth heatmap, suppress salt noise, keep soft intensity for ranking.
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=2.0, sigmaY=2.0)
    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    # Blend instead of hard thresholding to preserve AUROC/AUPR ranking.
    return np.maximum((0.85 * mask + 0.15 * opened).astype(np.uint8), opened // 2)


class Layer2Extractor(torch.nn.Module):
    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT
        backbone = models.resnet18(weights=weights)
        self.features = torch.nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, backbone.layer2,
        ).eval()
        for p in self.features.parameters():
            p.requires_grad_(False)
        self.transform = weights.transforms(crop_size=MODEL_SIZE, resize_size=MODEL_SIZE)
        # Deterministic spread over layer2's 128 channels. Smaller C keeps covariance stable with N=20.
        all_idx = np.linspace(0, 127, channels, dtype=np.int64)
        self.channel_idx = torch.from_numpy(all_idx).long()

    @torch.inference_mode()
    def extract(self, path: Path) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        x = self.transform(img).unsqueeze(0)
        feat = self.features(x).squeeze(0).cpu()  # 128,28,28
        return feat[self.channel_idx]


def fit_padim(feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # feats: N,C,H,W. Returns mean C,H,W and inv_cov H,W,C,C.
    n, c, h, w = feats.shape
    mean = feats.mean(axis=0).astype(np.float32)
    inv_cov = np.empty((h, w, c, c), dtype=np.float32)
    ident = np.eye(c, dtype=np.float32)
    for yi in range(h):
        for xi in range(w):
            x = feats[:, :, yi, xi]
            # np.cov rowvar=False => C,C. With N=20 and C<=12/16, invertible after shrinkage.
            cov = np.cov(x, rowvar=False).astype(np.float32)
            if cov.ndim == 0:
                cov = np.array([[float(cov)]], dtype=np.float32)
            cov += EPS * ident
            inv_cov[yi, xi] = np.linalg.pinv(cov).astype(np.float32)
    return mean, inv_cov


def mahalanobis_map(feat: np.ndarray, mean: np.ndarray, inv_cov: np.ndarray) -> np.ndarray:
    # feat/mean C,H,W, inv_cov H,W,C,C => H,W
    diff = (feat - mean).astype(np.float32)
    # h,w,c
    d = np.moveaxis(diff, 0, -1)
    dist2 = np.einsum("hwc,hwcd,hwd->hw", d, inv_cov, d, optimize=True)
    dist = np.sqrt(np.maximum(dist2, 0.0)).astype(np.float32)
    dist = cv2.GaussianBlur(dist, (0, 0), sigmaX=1.0, sigmaY=1.0)
    dist = cv2.resize(dist, IMAGE_SIZE, interpolation=cv2.INTER_CUBIC)
    return np.maximum(dist, 0).astype(np.float32)


def build_stats(train_root: Path, extractor: Layer2Extractor, stats_dir: Path) -> dict[str, list[PaDiMStats]]:
    stats_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, list[PaDiMStats]] = {}
    for class_dir in tqdm(sorted(p for p in train_root.iterdir() if p.is_dir()), desc="fit padim class"):
        per_view: list[PaDiMStats] = []
        samples = sorted(p for p in class_dir.iterdir() if p.is_dir())
        for view in VIEWS:
            npz = stats_dir / f"{class_dir.name}__{view}.npz"
            gray_path = stats_dir / f"{class_dir.name}__{view}_gray.png"
            if npz.exists() and gray_path.exists():
                z = np.load(npz)
                per_view.append(PaDiMStats(z["mean"], z["inv_cov"], read_gray_448(gray_path)))
                continue
            feats = []
            grays = []
            for sample in samples:
                p = sample / f"{view}.png"
                if p.exists():
                    feats.append(extractor.extract(p).numpy())
                    grays.append(read_gray_448(p))
            arr = np.stack(feats, axis=0)
            mean, inv_cov = fit_padim(arr)
            gray_template = np.median(np.stack(grays, axis=0), axis=0).astype(np.float32)
            np.savez_compressed(npz, mean=mean, inv_cov=inv_cov)
            cv2.imwrite(str(gray_path), gray_template.astype(np.uint8))
            per_view.append(PaDiMStats(mean, inv_cov, gray_template))
        stats[class_dir.name] = per_view
    return stats


def run(args: argparse.Namespace) -> Path:
    base = args.base
    train_root = base / "data/extracted/Train/Train"
    test_root = base / "data/extracted/Test_A/Test_A"
    out = base / f"outputs/padim_resnet18_c{args.channels}"
    masks_root = out / "predicted_masks"
    out.mkdir(parents=True, exist_ok=True)
    masks_root.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.threads)
    extractor = Layer2Extractor(channels=args.channels)
    stats = build_stats(train_root, extractor, out / "stats")

    rows: list[tuple[str, float]] = []
    debug = []
    for class_dir in tqdm(sorted(p for p in test_root.iterdir() if p.is_dir()), desc="predict padim"):
        for sample_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            out_sample = masks_root / class_dir.name / sample_dir.name
            out_sample.mkdir(parents=True, exist_ok=True)
            view_scores = []
            for view in VIEWS:
                img_path = sample_dir / f"{view}.png"
                mask_path = out_sample / f"{view}_mask.png"
                if not img_path.exists() or class_dir.name not in stats:
                    mask = np.zeros(IMAGE_SIZE, dtype=np.uint8)
                    view_scores.append(0.0)
                else:
                    st = stats[class_dir.name][view]
                    feat = extractor.extract(img_path).numpy()
                    fmap = mahalanobis_map(feat, st.mean, st.inv_cov)
                    gray = read_gray_448(img_path)
                    gdiff = np.abs(gray - st.gray_template)
                    fmask = robust_norm(fmap, 1, 99.5)
                    gmask = robust_norm(gdiff, 1, 99)
                    # Deep map for semantics + gray residual for sharp boundary.
                    mask = (0.82 * fmask + 0.18 * gmask).astype(np.uint8)
                    mask = postprocess_mask(mask)
                    view_score = 0.88 * float(np.percentile(fmap, 99.5)) + 0.12 * float(np.percentile(gdiff, 99) / 255.0)
                    view_scores.append(view_score)
                cv2.imwrite(str(mask_path), mask)
            # Top-k multi-view fusion: if any view is defective, max/top views should dominate.
            sv = sorted(view_scores, reverse=True)
            raw_score = 0.55 * sv[0] + 0.30 * sv[1] + 0.15 * float(np.mean(sv))
            # Class-level calibration will be monotonic enough; squashing prevents huge outliers.
            prob = 1.0 - math.exp(-max(raw_score, 0.0) / args.score_scale)
            group = f"{class_dir.name}/{sample_dir.name}"
            rows.append((group, prob))
            debug.append({"group_folder": group, "raw_score": raw_score, "prob": prob, "view_scores": view_scores})

    csv_path = out / "submission.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["group_folder", "anomaly_score"])
        writer.writerows(rows)
    (out / "debug_scores.json").write_text(json.dumps(debug[:200], ensure_ascii=False, indent=2), encoding="utf-8")

    expected = len(rows)
    mask_count = len(list(masks_root.rglob("*_mask.png")))
    if expected != 750 or mask_count != 3750:
        raise RuntimeError(f"bad counts samples={expected} masks={mask_count}")
    zip_path = base / "submissions" / f"submission_padim_resnet18_c{args.channels}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(csv_path, "submission.csv")
        for mask_path in sorted(masks_root.rglob("*_mask.png")):
            z.write(mask_path, mask_path.relative_to(out).as_posix())
    print(zip_path)
    print(f"samples={expected} masks={mask_count} bytes={zip_path.stat().st_size}")
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("D:/tianchi_csig_iad"))
    parser.add_argument("--channels", type=int, default=12, help="PaDiM channels; <= N normal samples is stable on CPU")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--score-scale", type=float, default=20.0)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
