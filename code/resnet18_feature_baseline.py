from __future__ import annotations

import argparse
import csv
import json
import math
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
from tqdm import tqdm

IMAGE_SIZE = 448
FEATURE_SIZE = 28
VIEWS = range(5)


class ResNetFeatureExtractor(torch.nn.Module):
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
        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=weights.transforms().mean, std=weights.transforms().std),
        ])

    @torch.no_grad()
    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        x = self.stem(batch)
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f1 = F.adaptive_avg_pool2d(f1, (FEATURE_SIZE, FEATURE_SIZE))
        f2 = F.interpolate(f2, size=(FEATURE_SIZE, FEATURE_SIZE), mode="bilinear", align_corners=False)
        f3 = F.interpolate(f3, size=(FEATURE_SIZE, FEATURE_SIZE), mode="bilinear", align_corners=False)
        feat = torch.cat([f1, f2, f3], dim=1)
        feat = F.normalize(feat, dim=1)
        return feat

    def load_image(self, path: Path) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        return self.transform(img)


def heatmap_to_mask(heatmap: np.ndarray) -> np.ndarray:
    heatmap = cv2.resize(heatmap.astype(np.float32), (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_CUBIC)
    lo, hi = np.percentile(heatmap, [1, 99.5])
    if hi <= lo:
        return np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    heatmap = np.clip((heatmap - lo) / (hi - lo), 0, 1)
    return (heatmap * 255).astype(np.uint8)


def image_paths(sample_dir: Path) -> list[Path]:
    return [sample_dir / f"{view}.png" for view in VIEWS]


def batched(items: list[Path], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def build_prototypes(train_root: Path, extractor: ResNetFeatureExtractor, batch_size: int, device: torch.device) -> dict[str, dict[int, torch.Tensor]]:
    prototypes: dict[str, dict[int, torch.Tensor]] = {}
    for class_dir in tqdm(sorted(p for p in train_root.iterdir() if p.is_dir()), desc="deep prototypes"):
        prototypes[class_dir.name] = {}
        samples = sorted(p for p in class_dir.iterdir() if p.is_dir())
        for view in VIEWS:
            paths = [sample / f"{view}.png" for sample in samples if (sample / f"{view}.png").exists()]
            feats = []
            for batch_paths in batched(paths, batch_size):
                batch = torch.stack([extractor.load_image(p) for p in batch_paths]).to(device)
                feats.append(extractor(batch).cpu())
            all_feats = torch.cat(feats, dim=0)
            proto = all_feats.mean(dim=0)
            proto = F.normalize(proto, dim=0)
            prototypes[class_dir.name][view] = proto
    return prototypes


def predict(test_root: Path, prototypes: dict[str, dict[int, torch.Tensor]], extractor: ResNetFeatureExtractor, output_dir: Path, batch_size: int, device: torch.device) -> Path:
    masks_root = output_dir / "predicted_masks"
    masks_root.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, float]] = []
    debug = []

    for class_dir in tqdm(sorted(p for p in test_root.iterdir() if p.is_dir()), desc="deep predict"):
        samples = sorted(p for p in class_dir.iterdir() if p.is_dir())
        all_view_paths = []
        metadata = []
        for sample in samples:
            for view in VIEWS:
                path = sample / f"{view}.png"
                if path.exists():
                    all_view_paths.append(path)
                    metadata.append((sample, view))
        view_results: dict[tuple[str, int], tuple[float, np.ndarray]] = {}
        for batch_paths, batch_meta in zip(batched(all_view_paths, batch_size), batched(metadata, batch_size)):
            batch = torch.stack([extractor.load_image(p) for p in batch_paths]).to(device)
            feats = extractor(batch).cpu()
            for feat, (sample, view) in zip(feats, batch_meta):
                proto = prototypes[class_dir.name][view]
                dist = 1.0 - (feat * proto).sum(dim=0)
                heat = dist.numpy()
                score = float(np.percentile(heat, 99))
                view_results[(sample.name, view)] = (score, heat)
        for sample in samples:
            out_sample = masks_root / class_dir.name / sample.name
            out_sample.mkdir(parents=True, exist_ok=True)
            scores = []
            for view in VIEWS:
                score, heat = view_results.get((sample.name, view), (0.0, np.zeros((FEATURE_SIZE, FEATURE_SIZE), dtype=np.float32)))
                scores.append(score)
                cv2.imwrite(str(out_sample / f"{view}_mask.png"), heatmap_to_mask(heat))
            group = f"{class_dir.name}/{sample.name}"
            final_score = float(np.mean(sorted(scores)[-2:]))
            rows.append((group, final_score))
            debug.append({"group_folder": group, "score": final_score, "view_scores": scores})

    csv_path = output_dir / "submission.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["group_folder", "anomaly_score"])
        writer.writerows(rows)
    (output_dir / "score_debug.json").write_text(json.dumps(debug[:100], indent=2), encoding="utf-8")

    zip_path = output_dir.parent.parent / "submissions/submission_resnet18_feature_baseline.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(csv_path, "submission.csv")
        for mask_path in sorted(masks_root.rglob("*_mask.png")):
            z.write(mask_path, mask_path.relative_to(output_dir).as_posix())
    return zip_path


def validate(zip_path: Path, expected_samples: int) -> None:
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        masks = [n for n in names if n.startswith("predicted_masks/") and n.endswith("_mask.png")]
        if "submission.csv" not in names:
            raise RuntimeError("missing submission.csv")
        if len(masks) != expected_samples * 5:
            raise RuntimeError(f"mask count {len(masks)} != {expected_samples * 5}")
    print(f"validated {zip_path} expected_samples={expected_samples}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-root", type=Path, default=Path("D:/tianchi_csig_iad/data/extracted/Train/Train"))
    parser.add_argument("--test-root", type=Path, default=Path("D:/tianchi_csig_iad/data/extracted/Test_A/Test_A"))
    parser.add_argument("--output-dir", type=Path, default=Path("D:/tianchi_csig_iad/outputs/resnet18_feature_baseline"))
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    extractor = ResNetFeatureExtractor().to(device)
    prototypes = build_prototypes(args.train_root, extractor, args.batch_size, device)
    zip_path = predict(args.test_root, prototypes, extractor, args.output_dir, args.batch_size, device)
    expected = sum(1 for c in args.test_root.iterdir() if c.is_dir() for s in c.iterdir() if s.is_dir())
    validate(zip_path, expected)
    print(zip_path)


if __name__ == "__main__":
    main()
