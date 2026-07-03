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
from torchvision import models, transforms
from tqdm import tqdm

IMAGE_SIZE = (448, 448)
MODEL_SIZE = 224
VIEWS = range(5)


@dataclass
class ClassViewStats:
    mean: np.ndarray
    std: np.ndarray
    gray_template: np.ndarray


def read_gray_448(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    if img.shape != IMAGE_SIZE:
        img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return img.astype(np.float32)


def robust_norm(arr: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(arr, [1, 99])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.uint8)
    out = np.clip((arr - lo) / (hi - lo), 0, 1)
    return (out * 255).astype(np.uint8)


class FeatureExtractor(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT
        backbone = models.resnet18(weights=weights)
        # Keep up to layer3 for spatial features, CPU-friendly.
        self.features = torch.nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, backbone.layer2, backbone.layer3,
        )
        self.features.eval()
        for p in self.features.parameters():
            p.requires_grad_(False)
        self.transform = weights.transforms(crop_size=MODEL_SIZE, resize_size=MODEL_SIZE)

    @torch.inference_mode()
    def extract(self, path: Path) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        x = self.transform(img).unsqueeze(0)
        feat = self.features(x).squeeze(0)  # C,H,W
        return feat.cpu()


def feature_map_anomaly(feat: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> np.ndarray:
    z = torch.abs((feat - mean) / (std + 1e-5))
    # combine channels robustly; mean+max gives both diffuse and sharp defects
    score = 0.6 * z.mean(dim=0) + 0.4 * z.amax(dim=0)
    score = score.unsqueeze(0).unsqueeze(0)
    score = F.interpolate(score, size=IMAGE_SIZE, mode="bilinear", align_corners=False).squeeze().numpy()
    return score.astype(np.float32)


def build_stats(train_root: Path, extractor: FeatureExtractor, stats_dir: Path) -> dict[str, list[ClassViewStats]]:
    stats_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, list[ClassViewStats]] = {}
    classes = sorted(p for p in train_root.iterdir() if p.is_dir())
    for class_dir in tqdm(classes, desc="build deep stats"):
        per_view: list[ClassViewStats] = []
        samples = sorted(p for p in class_dir.iterdir() if p.is_dir())
        for view in VIEWS:
            feat_path = stats_dir / f"{class_dir.name}__{view}.npz"
            gray_path = stats_dir / f"{class_dir.name}__{view}_gray.png"
            if feat_path.exists() and gray_path.exists():
                arr = np.load(feat_path)
                per_view.append(ClassViewStats(arr["mean"], arr["std"], read_gray_448(gray_path)))
                continue
            feats = []
            grays = []
            for sample in samples:
                p = sample / f"{view}.png"
                if not p.exists():
                    continue
                feats.append(extractor.extract(p).numpy())
                grays.append(read_gray_448(p))
            f = np.stack(feats, axis=0)
            mean = f.mean(axis=0).astype(np.float32)
            std = np.maximum(f.std(axis=0).astype(np.float32), 1e-4)
            gray_template = np.median(np.stack(grays, axis=0), axis=0).astype(np.float32)
            np.savez_compressed(feat_path, mean=mean, std=std)
            cv2.imwrite(str(gray_path), gray_template.astype(np.uint8))
            per_view.append(ClassViewStats(mean, std, gray_template))
        stats[class_dir.name] = per_view
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("D:/tianchi_csig_iad"))
    args = parser.parse_args()
    base = args.base
    train_root = base / "data/extracted/Train/Train"
    test_root = base / "data/extracted/Test_A/Test_A"
    out = base / "outputs/resnet_feature_baseline"
    masks_root = out / "predicted_masks"
    out.mkdir(parents=True, exist_ok=True)
    masks_root.mkdir(parents=True, exist_ok=True)

    extractor = FeatureExtractor()
    stats = build_stats(train_root, extractor, out / "stats")

    rows: list[tuple[str, float]] = []
    debug = []
    for class_dir in tqdm(sorted(p for p in test_root.iterdir() if p.is_dir()), desc="predict deep"):
        for sample_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            view_scores = []
            out_sample = masks_root / class_dir.name / sample_dir.name
            out_sample.mkdir(parents=True, exist_ok=True)
            for view in VIEWS:
                img_path = sample_dir / f"{view}.png"
                mask_path = out_sample / f"{view}_mask.png"
                if not img_path.exists() or class_dir.name not in stats:
                    mask = np.zeros(IMAGE_SIZE, dtype=np.uint8)
                    view_scores.append(0.0)
                else:
                    st = stats[class_dir.name][view]
                    feat = extractor.extract(img_path)
                    fmap = feature_map_anomaly(feat, torch.from_numpy(st.mean), torch.from_numpy(st.std))
                    gray = read_gray_448(img_path)
                    gdiff = np.abs(gray - st.gray_template)
                    # Normalize maps separately then blend. Deep features drive score; gray residual sharpens masks.
                    fmask = robust_norm(fmap)
                    gmask = robust_norm(gdiff)
                    mask = np.maximum((0.75 * fmask + 0.25 * gmask).astype(np.uint8), gmask // 3)
                    view_scores.append(float(0.75 * np.percentile(fmap, 99) + 0.25 * (np.percentile(gdiff, 99) / 255.0)))
                cv2.imwrite(str(mask_path), mask)
            score = float(np.mean(sorted(view_scores)[-2:]))
            # Rescale mildly into probability-ish range while preserving ranking.
            prob = 1.0 - math.exp(-max(score, 0.0))
            rows.append((f"{class_dir.name}/{sample_dir.name}", prob))
            debug.append({"group_folder": rows[-1][0], "score": score, "prob": prob, "view_scores": view_scores})

    csv_path = out / "submission.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["group_folder", "anomaly_score"])
        writer.writerows(rows)
    (out / "debug_scores.json").write_text(json.dumps(debug[:100], ensure_ascii=False, indent=2), encoding="utf-8")

    expected = len(rows)
    mask_count = len(list(masks_root.rglob("*_mask.png")))
    assert expected == 750, expected
    assert mask_count == 3750, mask_count
    zip_path = base / "submissions/submission_resnet_feature_baseline.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(csv_path, "submission.csv")
        for mask_path in sorted(masks_root.rglob("*_mask.png")):
            z.write(mask_path, mask_path.relative_to(out).as_posix())
    print(zip_path)
    print("samples", expected, "masks", mask_count, "size", zip_path.stat().st_size)


if __name__ == "__main__":
    main()
