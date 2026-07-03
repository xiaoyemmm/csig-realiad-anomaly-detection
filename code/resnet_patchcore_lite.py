from __future__ import annotations

import argparse
import csv
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm

IMAGE_SIZE = 448
FEATURE_SIZE = 28
VIEWS = range(5)


class FeatureExtractor(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        self.stem = torch.nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool)
        self.layer1 = model.layer1
        self.layer2 = model.layer2
        self.layer3 = model.layer3
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self.transform = T.Compose([
            T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            T.ToTensor(),
            T.Normalize(mean=weights.transforms().mean, std=weights.transforms().std),
        ])

    @torch.inference_mode()
    def forward_image(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        image = Image.open(path).convert("RGB")
        tensor = self.transform(image).unsqueeze(0)
        x = self.stem(tensor)
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f1 = F.adaptive_avg_pool2d(f1, (FEATURE_SIZE, FEATURE_SIZE))
        f2 = F.interpolate(f2, size=(FEATURE_SIZE, FEATURE_SIZE), mode="bilinear", align_corners=False)
        f3 = F.interpolate(f3, size=(FEATURE_SIZE, FEATURE_SIZE), mode="bilinear", align_corners=False)
        feat = torch.cat([f1, f2, f3], dim=1)
        feat = F.normalize(feat, p=2, dim=1)
        # C,H,W and flattened H*W,C
        arr = feat.squeeze(0).cpu().numpy().astype(np.float32)
        flat = arr.transpose(1, 2, 0).reshape(-1, arr.shape[0])
        return arr, flat


def robust_norm(arr: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(arr, [1, 99])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.uint8)
    arr = np.clip((arr - lo) / (hi - lo), 0, 1)
    return (arr * 255).astype(np.uint8)


def make_memory(train_root: Path, extractor: FeatureExtractor, output_dir: Path, max_patches_per_view: int = 2500) -> dict[str, dict[int, np.ndarray]]:
    memory_dir = output_dir / "memory"
    memory_dir.mkdir(parents=True, exist_ok=True)
    memory: dict[str, dict[int, np.ndarray]] = {}
    rng = np.random.default_rng(2026)
    for class_dir in tqdm(sorted(p for p in train_root.iterdir() if p.is_dir()), desc="build memory"):
        memory[class_dir.name] = {}
        samples = sorted(p for p in class_dir.iterdir() if p.is_dir())
        for view in VIEWS:
            cache = memory_dir / f"{class_dir.name}__{view}.npy"
            if cache.exists():
                memory[class_dir.name][view] = np.load(cache)
                continue
            patches = []
            for sample in samples:
                path = sample / f"{view}.png"
                if path.exists():
                    _, flat = extractor.forward_image(path)
                    patches.append(flat)
            all_patches = np.concatenate(patches, axis=0)
            if len(all_patches) > max_patches_per_view:
                idx = rng.choice(len(all_patches), size=max_patches_per_view, replace=False)
                all_patches = all_patches[idx]
            np.save(cache, all_patches.astype(np.float32))
            memory[class_dir.name][view] = all_patches.astype(np.float32)
    return memory


def nearest_distance(query: np.ndarray, bank: np.ndarray, chunk: int = 256) -> np.ndarray:
    # query: N,C normalized; bank: M,C normalized. L2^2 = 2 - 2*cos.
    outs = []
    bank_t = torch.from_numpy(bank.T)
    for start in range(0, len(query), chunk):
        q = torch.from_numpy(query[start:start + chunk])
        sim = q @ bank_t
        dist = 2.0 - 2.0 * sim.max(dim=1).values
        outs.append(dist.numpy())
    return np.concatenate(outs, axis=0)


def generate(train_root: Path, test_root: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    masks_root = output_dir / "predicted_masks"
    masks_root.mkdir(parents=True, exist_ok=True)
    extractor = FeatureExtractor()
    memory = make_memory(train_root, extractor, output_dir)
    rows = []
    for class_dir in tqdm(sorted(p for p in test_root.iterdir() if p.is_dir()), desc="predict deep"):
        for sample in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            scores = []
            out_sample = masks_root / class_dir.name / sample.name
            out_sample.mkdir(parents=True, exist_ok=True)
            for view in VIEWS:
                image_path = sample / f"{view}.png"
                if not image_path.exists() or class_dir.name not in memory:
                    heat = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
                    score = 0.0
                else:
                    _, flat = extractor.forward_image(image_path)
                    dist = nearest_distance(flat, memory[class_dir.name][view]).reshape(FEATURE_SIZE, FEATURE_SIZE)
                    score = float(np.percentile(dist, 99))
                    heat_small = robust_norm(dist)
                    heat = cv2.resize(heat_small, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_CUBIC)
                    heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=4)
                cv2.imwrite(str(out_sample / f"{view}_mask.png"), heat)
                scores.append(score)
            rows.append((f"{class_dir.name}/{sample.name}", float(np.mean(sorted(scores)[-2:]))))
    csv_path = output_dir / "submission.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["group_folder", "anomaly_score"])
        writer.writerows(rows)
    zip_path = output_dir.parent.parent / "submissions/submission_resnet_patchcore_lite.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(csv_path, "submission.csv")
        for mask_path in sorted(masks_root.rglob("*_mask.png")):
            z.write(mask_path, mask_path.relative_to(output_dir).as_posix())
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-root", type=Path, default=Path("D:/tianchi_csig_iad/data/extracted/Train/Train"))
    parser.add_argument("--test-root", type=Path, default=Path("D:/tianchi_csig_iad/data/extracted/Test_A/Test_A"))
    parser.add_argument("--output-dir", type=Path, default=Path("D:/tianchi_csig_iad/outputs/resnet_patchcore_lite"))
    args = parser.parse_args()
    zip_path = generate(args.train_root, args.test_root, args.output_dir)
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        masks = [n for n in names if n.startswith("predicted_masks/") and n.endswith("_mask.png")]
        assert "submission.csv" in names
        assert len(masks) == 3750, len(masks)
    print(zip_path)


if __name__ == "__main__":
    main()
