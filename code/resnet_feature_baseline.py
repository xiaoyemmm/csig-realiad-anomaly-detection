from __future__ import annotations

import argparse
import csv
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from torchvision import models, transforms

VIEWS = range(5)
IMAGE_SIZE = (448, 448)


def image_paths(root: Path):
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for sample_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            for view in VIEWS:
                p = sample_dir / f"{view}.png"
                if p.exists():
                    yield class_dir.name, sample_dir.name, view, p


def build_model(device: torch.device):
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    preprocess = weights.transforms()
    return model, preprocess


@torch.inference_mode()
def extract_features(root: Path, model, preprocess, device: torch.device, batch_size: int = 32):
    records = list(image_paths(root))
    feats = []
    meta = []
    for start in tqdm(range(0, len(records), batch_size), desc=f"features {root.name}"):
        batch_records = records[start:start + batch_size]
        imgs = []
        for cls, sample, view, path in batch_records:
            img = Image.open(path).convert("RGB")
            imgs.append(preprocess(img))
            meta.append((cls, sample, view, str(path)))
        x = torch.stack(imgs).to(device)
        f = model(x).detach().cpu().numpy().astype(np.float32)
        # L2 normalize for cosine-like distance.
        f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-8)
        feats.append(f)
    return meta, np.concatenate(feats, axis=0)


def load_stat_scores(stat_csv: Path) -> dict[str, float]:
    scores = {}
    if not stat_csv.exists():
        return scores
    with stat_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            scores[row["group_folder"]] = float(row["anomaly_score"])
    return scores


def minmax(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.array(list(values.values()), dtype=np.float32)
    lo, hi = float(np.percentile(arr, 2)), float(np.percentile(arr, 98))
    if hi <= lo:
        return {k: 0.0 for k in values}
    return {k: float(np.clip((v - lo) / (hi - lo), 0, 1)) for k, v in values.items()}


def ensure_black_mask(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        cv2.imwrite(str(path), np.zeros(IMAGE_SIZE, dtype=np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=Path("D:/tianchi_csig_iad"))
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()
    base = args.base
    train_root = base / "data/extracted/Train/Train"
    test_root = base / "data/extracted/Test_A/Test_A"
    out = base / "outputs/resnet_feature_baseline"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device)
    model, preprocess = build_model(device)

    train_meta, train_feats = extract_features(train_root, model, preprocess, device, args.batch_size)
    proto_acc = defaultdict(list)
    for (cls, sample, view, path), feat in zip(train_meta, train_feats):
        proto_acc[(cls, view)].append(feat)
    prototypes = {k: np.mean(v, axis=0).astype(np.float32) for k, v in proto_acc.items()}
    for k, v in prototypes.items():
        prototypes[k] = v / max(float(np.linalg.norm(v)), 1e-8)

    test_meta, test_feats = extract_features(test_root, model, preprocess, device, args.batch_size)
    feat_scores_by_sample = defaultdict(list)
    for (cls, sample, view, path), feat in zip(test_meta, test_feats):
        proto = prototypes.get((cls, view))
        if proto is None:
            score = 0.0
        else:
            # cosine distance, higher means more anomalous
            score = float(1.0 - np.dot(feat, proto))
        feat_scores_by_sample[f"{cls}/{sample}"].append(score)

    feat_scores = {k: float(np.mean(sorted(v)[-2:])) for k, v in feat_scores_by_sample.items()}
    feat_norm = minmax(feat_scores)
    stat_norm = minmax(load_stat_scores(base / "outputs/statistical_baseline/submission.csv"))

    rows = []
    for class_dir in sorted(p for p in test_root.iterdir() if p.is_dir()):
        for sample_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            group = f"{class_dir.name}/{sample_dir.name}"
            # Weighted ensemble: CNN semantic feature distance + pixel residual score.
            score = 0.65 * feat_norm.get(group, 0.0) + 0.35 * stat_norm.get(group, 0.0)
            rows.append((group, float(score)))

    csv_path = out / "submission.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["group_folder", "anomaly_score"])
        writer.writerows(rows)

    # Reuse statistical masks, which are valid 448x448 grayscale anomaly heatmaps.
    stat_masks = base / "outputs/statistical_baseline/predicted_masks"
    zip_path = base / "submissions/submission_resnet_feature_baseline.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(csv_path, "submission.csv")
        mask_count = 0
        for class_dir in sorted(p for p in test_root.iterdir() if p.is_dir()):
            for sample_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
                for view in VIEWS:
                    rel = Path(class_dir.name) / sample_dir.name / f"{view}_mask.png"
                    mask = stat_masks / rel
                    if not mask.exists():
                        tmp = out / "predicted_masks" / rel
                        ensure_black_mask(tmp)
                        mask = tmp
                    z.write(mask, (Path("predicted_masks") / rel).as_posix())
                    mask_count += 1
    debug = {
        "device": str(device),
        "rows": len(rows),
        "mask_count": mask_count,
        "zip": str(zip_path),
        "sample_scores": rows[:10],
    }
    (out / "debug.json").write_text(json.dumps(debug, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(debug, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
