from __future__ import annotations

import argparse
import csv
import math
import random
import shutil
import sys
import zipfile
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from dataset import get_data_transforms
from models import vit_encoder
from models.uad import Dinomaly
from models.vision_transformer import Attention, Block as VitBlock, LinearAttention2
from optimizers import StableAdamW
from utils import WarmupCosineScheduler, global_cosine, global_cosine_hm_percent

DINOMALY_UTILS = Path(__file__).resolve().parents[1] / "dinomaly"
if str(DINOMALY_UTILS) not in sys.path:
    sys.path.insert(0, str(DINOMALY_UTILS))
from csig_norm_utils import normal_half_percentiles


VIEWS = range(5)
OUTPUT_MASK_SIZE = 448


class CSIGTrainDataset(Dataset):
    def __init__(self, root: Path, transform):
        self.transform = transform
        self.items: list[Path] = []
        for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for sample_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
                for view in VIEWS:
                    path = sample_dir / f"{view}.png"
                    if path.exists():
                        self.items.append(path)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        img = Image.open(self.items[idx]).convert("RGB")
        return self.transform(img), 0


class CSIGTestDataset(Dataset):
    def __init__(self, root: Path, transform):
        self.transform = transform
        self.items: list[tuple[Path, str, int]] = []
        for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for sample_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
                group = f"{class_dir.name}/{sample_dir.name}"
                for view in VIEWS:
                    path = sample_dir / f"{view}.png"
                    if path.exists():
                        self.items.append((path, group, view))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, group, view = self.items[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), group, view


def setup_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def build_model(args, device: str):
    if args.lc == 0:
        fuse_layer_encoder = [[0], [1], [2], [3], [4], [5], [6], [7]]
        fuse_layer_decoder = [[0], [1], [2], [3], [4], [5], [6], [7]]
    elif args.lc == 1:
        fuse_layer_encoder = [[0, 1, 2, 3, 4, 5, 6, 7]]
        fuse_layer_decoder = [[0, 1, 2, 3, 4, 5, 6, 7]]
    elif args.lc == 2:
        fuse_layer_encoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
        fuse_layer_decoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
    elif args.lc == 3:
        fuse_layer_encoder = [[0, 1, 2], [3, 4, 5], [6, 7]]
        fuse_layer_decoder = [[0, 1, 2], [3, 4, 5], [6, 7]]
    elif args.lc == 4:
        fuse_layer_encoder = [[0, 1], [2, 3], [4, 5], [6, 7]]
        fuse_layer_decoder = [[0, 1], [2, 3], [4, 5], [6, 7]]
    elif args.lc == 11:
        fuse_layer_encoder = [[7]]
        fuse_layer_decoder = [[7]]
    elif args.lc == 12:
        fuse_layer_encoder = [[3], [7]]
        fuse_layer_decoder = [[3], [7]]
    elif args.lc == 14:
        fuse_layer_encoder = [[1], [3], [5], [7]]
        fuse_layer_decoder = [[1], [3], [5], [7]]
    else:
        raise ValueError(f"unsupported lc={args.lc}")

    encoder = vit_encoder.load(args.encoder)
    if "small" in args.encoder:
        embed_dim, num_heads = 384, 6
        target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    elif "base" in args.encoder:
        embed_dim, num_heads = 768, 12
        target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    elif "large" in args.encoder:
        embed_dim, num_heads = 1024, 16
        target_layers = [4, 6, 8, 10, 12, 14, 16, 18]
    else:
        raise ValueError("encoder must contain small/base/large")

    bottleneck = nn.ModuleList(
        [
            nn.Sequential(nn.Linear(embed_dim, 256), nn.Dropout(p=args.dropout)),
            nn.Sequential(
                nn.Linear(256, embed_dim * 4),
                nn.GELU(),
                nn.Dropout(p=args.dropout),
                nn.Linear(embed_dim * 4, embed_dim),
                nn.Dropout(p=args.dropout),
            ),
        ]
    )
    decoder = nn.ModuleList(
        [
            VitBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=4.0,
                qkv_bias=True,
                norm_layer=partial(nn.LayerNorm, eps=1e-8),
                attn=partial(LinearAttention2, eps=1e-8) if args.la else Attention,
            )
            for _ in range(8)
        ]
    )

    model = Dinomaly(
        encoder=encoder,
        bottleneck=bottleneck,
        decoder=decoder,
        target_layers=target_layers,
        remove_class_token=False,
        fuse_layer_encoder=fuse_layer_encoder,
        fuse_layer_decoder=fuse_layer_decoder,
        context_aware_recenter=bool(args.cr),
    ).to(device)
    model.init_weights()
    trainable = nn.ModuleList([bottleneck, decoder])
    return model, trainable


def gaussian_kernel(kernel_size: int = 5, sigma: float = 4.0, device: str = "cpu"):
    ax = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel = (kernel / kernel.sum()).view(1, 1, kernel_size, kernel_size)
    conv = nn.Conv2d(1, 1, kernel_size, bias=False, padding=kernel_size // 2)
    conv.weight.data = kernel
    conv.weight.requires_grad = False
    return conv.to(device)


def anomaly_map(en, de, out_size: int):
    maps = []
    for fs, ft in zip(en, de):
        one = 1 - F.cosine_similarity(fs, ft, dim=1)
        one = F.interpolate(one.unsqueeze(1), size=out_size, mode="bilinear", align_corners=True)
        maps.append(one)
    return torch.cat(maps, dim=1).mean(dim=1, keepdim=True)


def aggregate_view_scores(values: list[float], top1: float, top2: float) -> float:
    ordered = sorted(values, reverse=True)
    mean_w = max(0.0, 1.0 - top1 - top2)
    return float(top1 * ordered[0] + top2 * ordered[1] + mean_w * np.mean(values))


def train(args, model, trainable, transform, device: str) -> None:
    train_data = CSIGTrainDataset(args.train_root, transform)
    if not train_data:
        raise RuntimeError(f"no training images under {args.train_root}")
    loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
    )
    print(f"train views={len(train_data)} iters/epoch={len(loader)} total_iters={args.total_iters}", flush=True)

    optimizer = StableAdamW(
        [
            {"params": model.bottleneck[0].parameters(), "lr": args.lr * 0.1},
            {"params": model.bottleneck[1].parameters()},
            {"params": model.decoder.parameters()},
        ],
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=args.weight_decay,
        amsgrad=False,
        eps=1e-10,
    )
    scheduler = WarmupCosineScheduler(
        optimizer,
        final_ratio=args.lr_decay_ratio,
        total_epochs=args.total_iters,
        warmup_epochs=args.warmup_iters,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    it = 0
    n_epochs = int(math.ceil(args.total_iters / len(loader)))
    for epoch in range(n_epochs):
        model.train()
        losses: list[float] = []
        pbar = tqdm(loader, desc=f"train epoch {epoch + 1}/{n_epochs}", ncols=96)
        for img, _label in pbar:
            img = img.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=args.amp):
                en, de = model(img)
                p = min(args.ll_ratio * it / 1000, args.ll_ratio)
                if args.ll:
                    loss = global_cosine_hm_percent(en, de, p=p, factor=args.ll_factor)
                else:
                    loss = global_cosine(en, de)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at iter={it}: {float(loss.detach().cpu())}")

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(trainable.parameters(), max_norm=0.1)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            losses.append(float(loss.detach().cpu()))
            it += 1
            if losses:
                pbar.set_postfix(loss=f"{np.mean(losses[-50:]):.4f}", it=it)
            if it % args.save_every == 0:
                args.ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), args.ckpt)
                print(f"saved {args.ckpt} @ iter={it}", flush=True)
            if it >= args.total_iters:
                break
        print(f"epoch={epoch + 1} loss={np.mean(losses):.6f}", flush=True)
        if it >= args.total_iters:
            break

    args.ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.ckpt)
    print(f"final checkpoint={args.ckpt}", flush=True)


@torch.no_grad()
def infer(args, model, transform, device: str) -> None:
    test_data = CSIGTestDataset(args.test_root, transform)
    if not test_data:
        raise RuntimeError(f"no test images under {args.test_root}")
    loader = DataLoader(
        test_data,
        batch_size=args.infer_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
    )

    out_dir = args.out_dir
    masks_root = out_dir / "predicted_masks"
    if masks_root.exists():
        shutil.rmtree(masks_root)
    masks_root.mkdir(parents=True, exist_ok=True)

    model.eval()
    gauss = gaussian_kernel(device=device)
    raw_maps: dict[tuple[str, int], np.ndarray] = {}
    view_scores: dict[str, dict[int, float]] = {}
    pools: dict[tuple[str, int], list[np.ndarray]] = {}

    for img, groups, views in tqdm(loader, desc="infer", ncols=96):
        img = img.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=args.amp):
            en, de = model(img)
            amap = anomaly_map(en, de, img.shape[-1])
        amap = gauss(amap.float()).squeeze(1).cpu().numpy().astype(np.float32)

        for i in range(amap.shape[0]):
            group = groups[i]
            view = int(views[i])
            m = amap[i]
            raw_maps[(group, view)] = m
            flat = np.sort(m.reshape(-1))[::-1]
            k = max(1, int(flat.size * args.max_ratio))
            view_scores.setdefault(group, {})[view] = float(flat[:k].mean())
            cls = group.split("/", 1)[0]
            pools.setdefault((cls, view), []).append(m.reshape(-1)[:: args.pool_stride])

    lo: dict[tuple[str, int], float] = {}
    hi: dict[tuple[str, int], float] = {}
    for key, chunks in pools.items():
        lo[key], hi[key] = normal_half_percentiles(
            chunks,
            lo_pct=args.norm_lo_pct,
            hi_pct=args.norm_hi_pct,
        )

    rows: list[tuple[str, float]] = []
    for group in sorted(view_scores):
        cls, sample = group.split("/", 1)
        sample_dir = masks_root / cls / sample
        sample_dir.mkdir(parents=True, exist_ok=True)
        for view in VIEWS:
            m = raw_maps.get((group, view))
            if m is None:
                mask = np.zeros((OUTPUT_MASK_SIZE, OUTPUT_MASK_SIZE), dtype=np.uint8)
            else:
                denom = max(hi[(cls, view)] - lo[(cls, view)], 1e-6)
                norm = np.clip((m - lo[(cls, view)]) / denom, 0.0, 1.0)
                mask = cv2.resize(
                    np.clip(norm * 255.0, 0, 255).astype(np.uint8),
                    (OUTPUT_MASK_SIZE, OUTPUT_MASK_SIZE),
                    interpolation=cv2.INTER_CUBIC,
                )
            cv2.imwrite(str(sample_dir / f"{view}_mask.png"), mask)
        scores = [view_scores[group].get(view, 0.0) for view in VIEWS]
        rows.append((group, aggregate_view_scores(scores, args.top1_weight, args.top2_weight)))

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "submission.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group_folder", "anomaly_score"])
        writer.writerows(rows)

    args.zip_path.parent.mkdir(parents=True, exist_ok=True)
    if args.zip_path.exists():
        args.zip_path.unlink()
    with zipfile.ZipFile(args.zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(csv_path, "submission.csv")
        for mask_path in sorted(masks_root.rglob("*_mask.png")):
            z.write(mask_path, mask_path.relative_to(out_dir).as_posix())
    print(f"{args.zip_path} rows={len(rows)} masks={len(list(masks_root.rglob('*_mask.png')))} bytes={args.zip_path.stat().st_size}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--zip-path", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--encoder", default="dinov2reg_vit_base_14")
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--crop-size", type=int, default=392)
    parser.add_argument("--total-iters", type=int, default=40000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--infer-batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-iters", type=int, default=100)
    parser.add_argument("--lr-decay-ratio", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--la", type=int, default=1)
    parser.add_argument("--lc", type=int, default=2)
    parser.add_argument("--ll", type=int, default=1)
    parser.add_argument("--ll-ratio", type=float, default=0.9)
    parser.add_argument("--ll-factor", type=float, default=0.1)
    parser.add_argument("--cr", type=int, default=1)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--save-every", type=int, default=10000)
    parser.add_argument("--max-ratio", type=float, default=0.01)
    parser.add_argument("--top1-weight", type=float, default=0.60)
    parser.add_argument("--top2-weight", type=float, default=0.25)
    parser.add_argument("--norm-lo-pct", type=float, default=50.0)
    parser.add_argument("--norm-hi-pct", type=float, default=99.0)
    parser.add_argument("--pool-stride", type=int, default=37)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--infer-only", action="store_true")
    args = parser.parse_args()

    setup_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    transform, _ = get_data_transforms(args.image_size, args.crop_size)
    model, trainable = build_model(args, device)

    if args.infer_only:
        state = torch.load(args.ckpt, map_location="cpu")
        model.load_state_dict(state, strict=True)
    else:
        train(args, model, trainable, transform, device)
    infer(args, model, transform, device)


if __name__ == "__main__":
    main()
