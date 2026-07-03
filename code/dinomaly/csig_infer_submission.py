"""Dinomaly inference -> CSIG submission (submission.csv + predicted_masks/).

Drop into the root of a cloned guojiajeremy/Dinomaly checkout. Loads the
unified checkpoint trained by csig_train_uni.py and runs inference over Test_A.

Per (sample, view):
  anomaly_map = mean_layers(1 - cosine_sim(encoder, decoder)), upsampled to
  crop_size, gaussian-smoothed (sigma=4) -- exactly Dinomaly's eval recipe.
  view_score = mean of top-`max_ratio` map pixels (Dinomaly's sp_score).

Image-level CSV score per group = top-weighted aggregation over the 5 views
(anomaly may appear in only one view), matching our PatchCore aggregation.

Mask normalization is GLOBAL per (class, view): we collect raw float maps for
all test images first, then scale by a per-(class,view) percentile computed
across that class's NORMAL-looking maps. This avoids the per-image-stretch bug
that flattens P-AUROC. Masks are written as 448x448 uint8.

Usage:
    python csig_infer_submission.py \
        --data_path /path/to/Test_A/Test_A \
        --ckpt ./saved_csig/dinomaly_csig_vitb_uni/model.pth \
        --encoder dinov2reg_vit_base_14 \
        --out_dir outputs/dinomaly_vitb_uni \
        --zip_path submissions/submission_dinomaly_vitb_uni.zip
"""
from __future__ import annotations

import argparse
import csv
import os
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from dataset import get_data_transforms
from csig_dataset import CSIGTestDataset, list_class_dirs
from csig_norm_utils import normal_half_percentiles
from csig_pseudo_seg import PseudoSegHead, blend_anomaly_maps, unpack_dinomaly_checkpoint
from csig_train_uni import build_model

OUTPUT_MASK_SIZE = 448
VIEWS = range(5)


def get_gaussian_kernel(kernel_size=5, sigma=4.0, channels=1, device="cpu"):
    """Truncated Gaussian conv matching Dinomaly's eval (utils.get_gaussian_kernel).

    Official eval smooths the anomaly map with a 5x5, sigma=4 depthwise conv on
    the GPU *before* computing the top-max_ratio image score. Using scipy's
    full-width gaussian_filter(sigma=4) (~33x33 support) instead would over-blur
    both the mask and the score, diverging from the published recipe.
    """
    ax = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    kernel = kernel.view(1, 1, kernel_size, kernel_size).repeat(channels, 1, 1, 1)
    conv = torch.nn.Conv2d(channels, channels, kernel_size, groups=channels,
                           bias=False, padding=kernel_size // 2)
    conv.weight.data = kernel
    conv.weight.requires_grad = False
    return conv.to(device)


def cal_anomaly_map(en, de, out_size):
    """mean over layers of (1 - cosine), upsampled. en/de: lists of BxCxHxW."""
    maps = []
    for fs, ft in zip(en, de):
        a = 1 - F.cosine_similarity(fs, ft, dim=1)        # BxHxW
        a = a.unsqueeze(1)
        a = F.interpolate(a, size=out_size, mode="bilinear", align_corners=True)
        maps.append(a)
    amap = torch.cat(maps, dim=1).mean(dim=1, keepdim=False)  # BxHxW
    return amap


def aggregate_view_scores(view_scores, top1_w=0.60, top2_w=0.25):
    s = sorted(view_scores, reverse=True)
    mean_w = max(0.0, 1.0 - top1_w - top2_w)
    return top1_w * s[0] + top2_w * s[1] + mean_w * float(np.mean(view_scores))


@torch.no_grad()
def run(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    data_transform, _ = get_data_transforms(args.image_size, args.crop_size)

    model, _ = build_model(args.encoder, device)
    state = torch.load(args.ckpt, map_location="cpu")
    model_state, seg_state, meta = unpack_dinomaly_checkpoint(state)
    model.load_state_dict(model_state, strict=True)
    model.eval()
    seg_head = None
    seg_head_direct = False
    if seg_state is not None and not args.no_seg_head:
        hidden = int(meta.get("pseudo_seg_hidden_channels", args.pseudo_seg_hidden_channels))
        seg_head = PseudoSegHead(hidden_channels=hidden).to(device)
        seg_head.load_state_dict(seg_state, strict=True)
        seg_head.eval()
        seg_head_direct = args.seg_head_direct
        print(f"[infer] loaded pseudo segmentation head hidden={hidden} direct_masks={seg_head_direct}")
    elif seg_state is not None:
        print("[infer] checkpoint has pseudo segmentation head, but --no-seg-head disabled it")
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
        if seg_head is not None:
            seg_head = seg_head.to(memory_format=torch.channels_last)

    # Gaussian smoother matching Dinomaly's eval (5x5, sigma=4), applied on-device.
    gauss = get_gaussian_kernel(kernel_size=5, sigma=4.0, channels=1, device=device)

    out_dir = Path(args.out_dir)
    masks_root = out_dir / "predicted_masks"
    masks_root.mkdir(parents=True, exist_ok=True)

    item_list = [d.name for d in list_class_dirs(args.data_path)]

    seg_blend_alpha = max(0.0, min(1.0, float(args.seg_blend_alpha)))
    needs_recon_for_blend = seg_head is not None and seg_blend_alpha < 1.0

    # Pass 1: compute raw float anomaly maps + per-view scores; keep in memory
    # grouped by class so we can derive a global per-(class,view) scale.
    raw_maps: dict[tuple[str, int], np.ndarray] = {}   # (group,view) -> primary HxW float32
    recon_maps: dict[tuple[str, int], np.ndarray] = {}  # raw reconstruction residual maps for blending
    group_view_score: dict[str, dict[int, float]] = {}
    # collect class-level map value pools for global normalization
    class_view_pool: dict[tuple[str, int], list[np.ndarray]] = {}
    recon_view_pool: dict[tuple[str, int], list[np.ndarray]] = {}

    for item in item_list:
        ds = CSIGTestDataset(args.data_path, item, data_transform)
        loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size,
                                             shuffle=False, num_workers=args.num_workers,
                                             pin_memory=True,
                                             persistent_workers=args.num_workers > 0,
                                             prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None)
        for img, groups, views in loader:
            img = img.to(device, non_blocking=True)
            if args.channels_last:
                img = img.to(memory_format=torch.channels_last)
            with torch.cuda.amp.autocast(enabled=args.amp):
                en, de = model(img)
                amap = cal_anomaly_map(en, de, img.shape[-1])      # BxHxW
            # Official eval recipe: 5x5 sigma=4 Gaussian conv on the map BEFORE
            # scoring. Do it batched on-device, then move to CPU.
            recon_map = gauss(amap.unsqueeze(1).float())           # Bx1xHxW
            if seg_head is not None:
                with torch.cuda.amp.autocast(enabled=args.amp):
                    score_map = torch.sigmoid(seg_head(recon_map.float()))
            else:
                score_map = recon_map
            amap_np = score_map.squeeze(1).cpu().numpy().astype(np.float32)
            recon_np = recon_map.squeeze(1).cpu().numpy().astype(np.float32)
            for b in range(amap_np.shape[0]):
                m = amap_np[b]
                recon_m = recon_np[b]
                group = groups[b]
                view = int(views[b])
                raw_maps[(group, view)] = m
                recon_maps[(group, view)] = recon_m
                # view score = mean of top max_ratio pixels
                flat = np.sort(m.ravel())[::-1]
                k = max(1, int(flat.shape[0] * args.max_ratio))
                score = float(flat[:k].mean())
                group_view_score.setdefault(group, {})[view] = score
                cls = group.split("/", 1)[0]
                # subsample pixels for the global percentile pool (memory)
                if not seg_head_direct:
                    pool = class_view_pool.setdefault((cls, view), [])
                    pool.append(m.reshape(-1)[::args.pool_stride])
                if needs_recon_for_blend or seg_head is None:
                    recon_pool = recon_view_pool.setdefault((cls, view), [])
                    recon_pool.append(recon_m.reshape(-1)[::args.pool_stride])
        print(f"[infer] {item} done")

    # Per-(class,view) global scale from the normal-looking half of test maps.
    # Using all maps lets defect pixels inflate hi and compress true defects.
    scale_hi: dict[tuple[str, int], float] = {}
    scale_lo: dict[tuple[str, int], float] = {}
    if not seg_head_direct:
        for key, chunks in class_view_pool.items():
            scale_lo[key], scale_hi[key] = normal_half_percentiles(
                chunks,
                lo_pct=args.norm_lo_pct,
                hi_pct=args.norm_hi_pct,
            )
    recon_scale_hi: dict[tuple[str, int], float] = {}
    recon_scale_lo: dict[tuple[str, int], float] = {}
    if needs_recon_for_blend or seg_head is None:
        for key, chunks in recon_view_pool.items():
            recon_scale_lo[key], recon_scale_hi[key] = normal_half_percentiles(
                chunks,
                lo_pct=args.norm_lo_pct,
                hi_pct=args.norm_hi_pct,
            )

    # Pass 2: write masks with global scaling + write CSV
    rows: list[tuple[str, float]] = []
    for group in sorted(group_view_score):
        cls, sample = group.split("/", 1)
        out_sample = masks_root / cls / sample
        out_sample.mkdir(parents=True, exist_ok=True)
        for view in VIEWS:
            m = raw_maps.get((group, view))
            if m is None:
                heat = np.zeros((OUTPUT_MASK_SIZE, OUTPUT_MASK_SIZE), np.uint8)
            else:
                if seg_head is not None and seg_head_direct:
                    seg_norm = np.clip(m, 0.0, 1.0)
                    if needs_recon_for_blend:
                        recon_m = recon_maps[(group, view)]
                        recon_lo = recon_scale_lo[(cls, view)]
                        recon_hi = recon_scale_hi[(cls, view)]
                        recon_denom = max(recon_hi - recon_lo, 1e-6)
                        recon_norm_np = np.clip((recon_m - recon_lo) / recon_denom, 0.0, 1.0)
                        norm_t = blend_anomaly_maps(
                            torch.from_numpy(seg_norm).unsqueeze(0).unsqueeze(0),
                            torch.from_numpy(recon_norm_np).unsqueeze(0).unsqueeze(0),
                            alpha=seg_blend_alpha,
                        )
                        norm = norm_t.squeeze(0).squeeze(0).numpy()
                    else:
                        norm = seg_norm
                elif seg_head_direct:
                    recon_lo = recon_scale_lo[(cls, view)]
                    recon_hi = recon_scale_hi[(cls, view)]
                    recon_denom = max(recon_hi - recon_lo, 1e-6)
                    norm = np.clip((m - recon_lo) / recon_denom, 0.0, 1.0)
                else:
                    lo = scale_lo[(cls, view)]
                    hi = scale_hi[(cls, view)]
                    denom = max(hi - lo, 1e-6)
                    norm = np.clip((m - lo) / denom, 0.0, 1.0)
                heat = (norm * 255.0).astype(np.uint8)
                if heat.shape != (OUTPUT_MASK_SIZE, OUTPUT_MASK_SIZE):
                    heat = cv2.resize(heat, (OUTPUT_MASK_SIZE, OUTPUT_MASK_SIZE),
                                      interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(str(out_sample / f"{view}_mask.png"), heat)

        vs = [group_view_score[group].get(v, 0.0) for v in VIEWS]
        rows.append((group, aggregate_view_scores(vs, args.top1_weight, args.top2_weight)))

    csv_path = out_dir / "submission.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group_folder", "anomaly_score"])
        w.writerows(rows)

    # zip
    zip_path = Path(args.zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.write(csv_path, "submission.csv")
        for mp in sorted(masks_root.rglob("*_mask.png")):
            z.write(mp, mp.relative_to(out_dir).as_posix())
    n_masks = len(list(masks_root.rglob("*_mask.png")))
    print(f"{zip_path}  rows={len(rows)} masks={n_masks} bytes={zip_path.stat().st_size}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True,
                        help="CSIG Test_A root, e.g. .../Test_A/Test_A")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--encoder", type=str, default="dinov2reg_vit_base_14",
                        choices=["dinov2reg_vit_small_14", "dinov2reg_vit_base_14", "dinov2reg_vit_large_14"])
    parser.add_argument("--image_size", type=int, default=448)
    parser.add_argument("--crop_size", type=int, default=392)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=4)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--channels_last", action="store_true", default=True)
    parser.add_argument("--no-channels-last", dest="channels_last", action="store_false")
    parser.add_argument("--no-seg-head", action="store_true",
                        help="ignore pseudo segmentation head even if the checkpoint contains one")
    parser.add_argument("--pseudo_seg_hidden_channels", type=int, default=16,
                        help="fallback hidden size when old composite checkpoints have no meta")
    parser.add_argument("--seg-head-direct", dest="seg_head_direct", action="store_true", default=True,
                        help="write segmentation-head probabilities directly as masks")
    parser.add_argument("--seg-head-global-norm", dest="seg_head_direct", action="store_false",
                        help="apply class/view normal-half global normalization to segmentation-head maps")
    parser.add_argument("--seg-blend-alpha", type=float, default=1.0,
                        help="when using seg-head-direct, blend seg sigmoid with normalized reconstruction map; "
                             "1.0=pure seg head, 0.7 keeps 30% reconstruction map")
    parser.add_argument("--max_ratio", type=float, default=0.01,
                        help="fraction of top map pixels averaged for the image score")
    parser.add_argument("--top1_weight", type=float, default=0.60)
    parser.add_argument("--top2_weight", type=float, default=0.25)
    parser.add_argument("--norm_lo_pct", type=float, default=50.0,
                        help="per class/view low percentile -> 0 in mask")
    parser.add_argument("--norm_hi_pct", type=float, default=99.0,
                        help="per class/view high percentile -> 255 in mask")
    parser.add_argument("--pool_stride", type=int, default=37,
                        help="pixel subsample stride when building the global percentile pool")
    parser.add_argument("--out_dir", type=str, default="outputs/dinomaly_vitb_uni")
    parser.add_argument("--zip_path", type=str, default="submissions/submission_dinomaly_vitb_uni.zip")
    args = parser.parse_args()
    run(args)
