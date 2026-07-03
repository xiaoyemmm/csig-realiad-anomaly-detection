from __future__ import annotations

import argparse
import csv
import json
import zipfile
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


class ResNet18Layer2(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        self.features = torch.nn.Sequential(
            model.conv1,
            model.bn1,
            model.relu,
            model.maxpool,
            model.layer1,
            model.layer2,
        )
        self.transform = weights.transforms()
        self.eval()
        for param in self.parameters():
            param.requires_grad_(False)

    @torch.inference_mode()
    def forward_paths(self, paths: list[Path], device: torch.device) -> torch.Tensor:
        images = []
        for path in paths:
            img = Image.open(path).convert("RGB")
            images.append(self.transform(img))
        batch = torch.stack(images).to(device)
        feat = self.features(batch)
        feat = F.normalize(feat, p=2, dim=1)
        return feat.cpu()


def batched(paths: list[Path], batch_size: int):
    for index in range(0, len(paths), batch_size):
        yield paths[index:index + batch_size]


def get_view_paths(sample_dirs: list[Path], view: int) -> list[Path]:
    return [sample / f"{view}.png" for sample in sample_dirs if (sample / f"{view}.png").exists()]


def compute_train_templates(
    train_root: Path,
    extractor: ResNet18Layer2,
    device: torch.device,
    cache_path: Path,
    batch_size: int,
) -> dict[str, dict[int, torch.Tensor]]:
    if cache_path.exists():
        raw = torch.load(cache_path, map_location="cpu")
        return {cls: {int(view): tensor for view, tensor in views.items()} for cls, views in raw.items()}

    templates: dict[str, dict[int, torch.Tensor]] = {}
    class_dirs = sorted(p for p in train_root.iterdir() if p.is_dir())
    for class_dir in tqdm(class_dirs, desc="train class"):
        sample_dirs = sorted(p for p in class_dir.iterdir() if p.is_dir())
        templates[class_dir.name] = {}
        for view in VIEWS:
            paths = get_view_paths(sample_dirs, view)
            feats = []
            for chunk in batched(paths, batch_size):
                feats.append(extractor.forward_paths(chunk, device))
            stack = torch.cat(feats, dim=0)
            templates[class_dir.name][view] = stack.mean(dim=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(templates, cache_path)
    return templates


def anomaly_from_feature(feature: torch.Tensor, template: torch.Tensor) -> tuple[float, np.ndarray]:
    # feature/template: CxHxW, cosine distance because vectors are normalized.
    sim = (feature * template).sum(dim=0)
    dist = (1.0 - sim).clamp_min(0)
    score = float(torch.quantile(dist.flatten(), 0.995).item())
    mask = dist.unsqueeze(0).unsqueeze(0)
    mask = F.interpolate(mask, size=IMAGE_SIZE, mode="bilinear", align_corners=False)[0, 0].numpy()
    lo, hi = np.percentile(mask, [2, 99.5])
    if hi <= lo:
        mask_u8 = np.zeros(IMAGE_SIZE, dtype=np.uint8)
    else:
        mask_u8 = (np.clip((mask - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    mask_u8 = cv2.GaussianBlur(mask_u8, (9, 9), 0)
    return score, mask_u8


def generate_submission(args: argparse.Namespace) -> Path:
    base = Path(args.base)
    train_root = base / "data/extracted/Train/Train"
    test_root = base / "data/extracted/Test_A/Test_A"
    output_dir = base / "outputs/resnet18_layer2_feature"
    masks_root = output_dir / "predicted_masks"
    output_dir.mkdir(parents=True, exist_ok=True)
    masks_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.set_num_threads(max(1, args.threads))
    extractor = ResNet18Layer2().to(device)
    templates = compute_train_templates(train_root, extractor, device, output_dir / "templates.pt", args.batch_size)

    rows: list[tuple[str, float]] = []
    debug = []
    class_dirs = sorted(p for p in test_root.iterdir() if p.is_dir())
    for class_dir in tqdm(class_dirs, desc="test class"):
        sample_dirs = sorted(p for p in class_dir.iterdir() if p.is_dir())
        for sample_dir in sample_dirs:
            paths = [sample_dir / f"{view}.png" for view in VIEWS]
            feats_by_view: dict[int, torch.Tensor] = {}
            existing = [(view, path) for view, path in enumerate(paths) if path.exists()]
            for chunk in batched([p for _, p in existing], args.batch_size):
                batch_feats = extractor.forward_paths(chunk, device)
                for path, feat in zip(chunk, batch_feats):
                    view = int(path.stem)
                    feats_by_view[view] = feat
            view_scores = []
            out_sample = masks_root / class_dir.name / sample_dir.name
            out_sample.mkdir(parents=True, exist_ok=True)
            for view in VIEWS:
                if view in feats_by_view and class_dir.name in templates:
                    score, mask = anomaly_from_feature(feats_by_view[view], templates[class_dir.name][view])
                else:
                    score, mask = 0.0, np.zeros(IMAGE_SIZE, dtype=np.uint8)
                view_scores.append(score)
                cv2.imwrite(str(out_sample / f"{view}_mask.png"), mask)
            sample_score = float(np.mean(sorted(view_scores)[-2:]))
            group_folder = f"{class_dir.name}/{sample_dir.name}"
            rows.append((group_folder, sample_score))
            debug.append({"group_folder": group_folder, "score": sample_score, "view_scores": view_scores})

    csv_path = output_dir / "submission.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["group_folder", "anomaly_score"])
        writer.writerows(rows)
    (output_dir / "score_debug.json").write_text(json.dumps(debug[:100], indent=2), encoding="utf-8")

    expected = sum(1 for c in test_root.iterdir() if c.is_dir() for s in c.iterdir() if s.is_dir())
    mask_count = len(list(masks_root.rglob("*_mask.png")))
    if len(rows) != expected or mask_count != expected * 5:
        raise RuntimeError(f"bad counts rows={len(rows)} expected={expected} masks={mask_count}")

    zip_path = base / "submissions/submission_resnet18_layer2_feature.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(csv_path, "submission.csv")
        for mask_path in sorted(masks_root.rglob("*_mask.png")):
            z.write(mask_path, mask_path.relative_to(output_dir).as_posix())
    print(zip_path)
    print(f"samples={len(rows)} masks={mask_count} bytes={zip_path.stat().st_size}")
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="D:/tianchi_csig_iad")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    generate_submission(args)


if __name__ == "__main__":
    main()
