"""Multi-class Dinomaly training for the CSIG Real-IAD-Variety task.

Drop this into the root of a cloned guojiajeremy/Dinomaly checkout next to
dinomaly_realiad_uni.py. It mirrors that script's model/optimizer/loss exactly
but swaps in CSIGTrainDataset (all 50 classes, normal-only, no GT) and removes
the internal AUROC eval (we have no test labels). Inference + submission is a
separate step (csig_infer_submission.py).

Usage (cloud GPU):
    python csig_train_uni.py \
        --data_path /path/to/Train/Train \
        --encoder dinov2reg_vit_base_14 \
        --total_iters 50000 \
        --batch_size 16 \
        --save_dir ./saved_csig \
        --save_name dinomaly_csig_vitb_uni

ViT-L is stronger (use --encoder dinov2reg_vit_large_14) if VRAM/time allow.
"""
from __future__ import annotations

import argparse
import os
import random
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_
from torch.utils.data import ConcatDataset

from dataset import get_data_transforms
from csig_dataset import CSIGTrainDataset, list_class_dirs
from csig_pseudo_seg import (
    PseudoSegHead,
    amp_dtype_from_name,
    ensure_finite_loss,
    feature_anomaly_map,
    grad_scaler_enabled,
    make_cutpaste_batch,
    pack_dinomaly_checkpoint,
)
from models.uad import ViTill
from models import vit_encoder
from models.vision_transformer import Block as VitBlock, bMlp, LinearAttention2
from optimizers import StableAdamW
from utils import global_cosine_hm_percent, WarmCosineScheduler


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    # TF32 on Ampere+ (3090/4090/A100): large matmul/conv speedup, negligible
    # accuracy impact for this reconstruction task.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def build_model(encoder_name: str, device: str):
    target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    fuse_layer_encoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
    fuse_layer_decoder = [[0, 1, 2, 3], [4, 5, 6, 7]]

    encoder = vit_encoder.load(encoder_name)
    if "small" in encoder_name:
        embed_dim, num_heads = 384, 6
    elif "base" in encoder_name:
        embed_dim, num_heads = 768, 12
    elif "large" in encoder_name:
        embed_dim, num_heads = 1024, 16
        target_layers = [4, 6, 8, 10, 12, 14, 16, 18]
    else:
        raise ValueError("encoder must contain small/base/large")

    bottleneck = nn.ModuleList([bMlp(embed_dim, embed_dim * 4, embed_dim, drop=0.4)])
    decoder = nn.ModuleList([
        VitBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=4.,
                 qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8),
                 attn_drop=0., attn=LinearAttention2)
        for _ in range(8)
    ])

    model = ViTill(
        encoder=encoder, bottleneck=bottleneck, decoder=decoder,
        target_layers=target_layers, mask_neighbor_size=0,
        fuse_layer_encoder=fuse_layer_encoder, fuse_layer_decoder=fuse_layer_decoder,
    ).to(device)

    trainable = nn.ModuleList([bottleneck, decoder])
    for m in trainable.modules():
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    return model, trainable


def save_training_checkpoint(path: str, model: nn.Module, seg_head: nn.Module | None, args) -> None:
    meta = {}
    if seg_head is not None:
        meta = {
            "pseudo_seg_lambda": float(args.pseudo_seg_lambda),
            "pseudo_seg_hidden_channels": int(args.pseudo_seg_hidden_channels),
            "seg_pos_weight": float(args.seg_pos_weight),
            "cutpaste_min_area": float(args.cutpaste_min_area),
            "cutpaste_max_area": float(args.cutpaste_max_area),
        }
    state = pack_dinomaly_checkpoint(
        model_state=model.state_dict(),
        seg_head_state=seg_head.state_dict() if seg_head is not None else None,
        meta=meta,
    )
    torch.save(state, path)


def train(args):
    setup_seed(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_size, crop_size = args.image_size, args.crop_size
    data_transform, _ = get_data_transforms(image_size, crop_size)

    class_dirs = list_class_dirs(args.data_path)
    item_list = [d.name for d in class_dirs]
    print(f"classes={len(item_list)}: {item_list}")

    train_sets = [CSIGTrainDataset(args.data_path, item, data_transform) for item in item_list]
    train_data = ConcatDataset(train_sets)
    train_loader = torch.utils.data.DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=True, pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
    )
    print(f"train images={len(train_data)} iters/epoch={len(train_loader)}")

    model, trainable = build_model(args.encoder, device)
    seg_head: PseudoSegHead | None = None
    train_params = list(trainable.parameters())
    if args.pseudo_seg_lambda > 0:
        seg_head = PseudoSegHead(hidden_channels=args.pseudo_seg_hidden_channels).to(device)
        train_params.extend(seg_head.parameters())
        print(
            "pseudo_seg=on "
            f"lambda={args.pseudo_seg_lambda} hidden={args.pseudo_seg_hidden_channels} "
            f"cutpaste_area=[{args.cutpaste_min_area},{args.cutpaste_max_area}] "
            f"pos_weight={args.seg_pos_weight}"
        )
    else:
        print("pseudo_seg=off")

    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
        if seg_head is not None:
            seg_head = seg_head.to(memory_format=torch.channels_last)
    optimizer = StableAdamW([{"params": train_params}],
                            lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4,
                            amsgrad=True, eps=1e-10)
    lr_scheduler = WarmCosineScheduler(optimizer, base_value=args.lr, final_value=args.lr * 0.1,
                                       total_iters=args.total_iters, warmup_iters=100)

    save_path = os.path.join(args.save_dir, args.save_name)
    os.makedirs(save_path, exist_ok=True)

    it = 0
    n_epochs = int(np.ceil(args.total_iters / len(train_loader)))
    amp_dtype = amp_dtype_from_name(args.amp_dtype)
    scaler = torch.cuda.amp.GradScaler(enabled=grad_scaler_enabled(args.amp, amp_dtype))
    pos_weight = torch.tensor([args.seg_pos_weight], device=device, dtype=torch.float32)
    print(f"amp={'on' if args.amp else 'off'} dtype={args.amp_dtype} grad_scaler={scaler.is_enabled()}")
    nonfinite_steps = 0
    for epoch in range(n_epochs):
        model.train()
        if seg_head is not None:
            seg_head.train()
        loss_list = []
        recon_loss_list = []
        seg_loss_list = []
        for img, _label in train_loader:
            img = img.to(device, non_blocking=True)
            if args.channels_last:
                img = img.to(memory_format=torch.channels_last)
            p_final = 0.9
            p = min(p_final * it / 1000, p_final)
            with torch.cuda.amp.autocast(enabled=args.amp, dtype=amp_dtype):
                en, de = model(img)
                recon_loss = global_cosine_hm_percent(en, de, p=p, factor=0.1)
                loss = recon_loss
                seg_loss = None

                if seg_head is not None:
                    pseudo_img, pseudo_mask = make_cutpaste_batch(
                        img,
                        min_area=args.cutpaste_min_area,
                        max_area=args.cutpaste_max_area,
                        min_aspect=args.cutpaste_min_aspect,
                        max_aspect=args.cutpaste_max_aspect,
                        probability=args.cutpaste_prob,
                    )
                    if args.channels_last:
                        pseudo_img = pseudo_img.to(memory_format=torch.channels_last)
                    pseudo_en, pseudo_de = model(pseudo_img)
                    pseudo_map = feature_anomaly_map(pseudo_en, pseudo_de, out_size=pseudo_img.shape[-2:])
                    seg_logits = seg_head(pseudo_map.float())
                    target = pseudo_mask.float()
                    if target.shape[-2:] != seg_logits.shape[-2:]:
                        target = F.interpolate(target, size=seg_logits.shape[-2:], mode="nearest")
                    seg_loss = F.binary_cross_entropy_with_logits(
                        seg_logits.float(),
                        target,
                        pos_weight=pos_weight,
                    )
                    loss = recon_loss + args.pseudo_seg_lambda * seg_loss
                if not bool(torch.isfinite(loss.detach()).all().item()):
                    nonfinite_steps += 1
                    if nonfinite_steps > args.max_nonfinite_steps:
                        ensure_finite_loss(loss)
                    print(
                        f"skip nonfinite loss #{nonfinite_steps} "
                        f"at iter {it + 1}/{args.total_iters}",
                        flush=True,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    continue

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(train_params, max_norm=0.1)
            scaler.step(optimizer)
            scaler.update()
            lr_scheduler.step()

            loss_list.append(loss.item())
            recon_loss_list.append(recon_loss.item())
            if seg_loss is not None:
                seg_loss_list.append(seg_loss.item())
            it += 1
            if it % 100 == 0:
                msg = (
                    f"iter [{it}/{args.total_iters}] "
                    f"loss={np.mean(loss_list):.4f} recon={np.mean(recon_loss_list):.4f}"
                )
                if seg_loss_list:
                    msg += f" seg={np.mean(seg_loss_list):.4f}"
                print(msg)
                loss_list = []
                recon_loss_list = []
                seg_loss_list = []
            if it % args.save_every == 0 or it == args.total_iters:
                ckpt = os.path.join(save_path, "model.pth")
                save_training_checkpoint(ckpt, model, seg_head, args)
                print(f"saved {ckpt} @ it={it}")
            if it >= args.total_iters:
                break
        if it >= args.total_iters:
            break

    ckpt = os.path.join(save_path, "model.pth")
    save_training_checkpoint(ckpt, model, seg_head, args)
    print(f"final checkpoint: {ckpt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True,
                        help="CSIG Train root, e.g. .../Train/Train")
    parser.add_argument("--encoder", type=str, default="dinov2reg_vit_base_14",
                        choices=["dinov2reg_vit_small_14", "dinov2reg_vit_base_14", "dinov2reg_vit_large_14"])
    parser.add_argument("--image_size", type=int, default=448)
    parser.add_argument("--crop_size", type=int, default=392)
    parser.add_argument("--total_iters", type=int, default=50000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=4,
                        help="batches prefetched per worker; raise to hide 3599px decode latency")
    parser.add_argument("--amp", action="store_true", default=True,
                        help="mixed-precision training (default on; big GPU-util win)")
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--amp-dtype", type=str, default="fp16", choices=["fp16", "bf16"],
                        help="autocast dtype; bf16 is more stable on RTX 50/CUDA 13")
    parser.add_argument("--channels_last", action="store_true", default=True,
                        help="channels_last memory format for conv throughput")
    parser.add_argument("--no-channels-last", dest="channels_last", action="store_false")
    parser.add_argument("--pseudo_seg_lambda", type=float, default=0.2,
                        help="lambda for CutPaste pseudo-anomaly BCE loss; set 0 to disable")
    parser.add_argument("--pseudo_seg_hidden_channels", type=int, default=16,
                        help="hidden channels of the two-layer pseudo segmentation head")
    parser.add_argument("--seg_pos_weight", type=float, default=4.0,
                        help="positive-pixel weight for BCEWithLogitsLoss")
    parser.add_argument("--cutpaste_min_area", type=float, default=0.02)
    parser.add_argument("--cutpaste_max_area", type=float, default=0.15)
    parser.add_argument("--cutpaste_min_aspect", type=float, default=0.3)
    parser.add_argument("--cutpaste_max_aspect", type=float, default=3.3)
    parser.add_argument("--cutpaste_prob", type=float, default=1.0)
    parser.add_argument("--save_every", type=int, default=10000)
    parser.add_argument("--max_nonfinite_steps", type=int, default=0,
                        help="skip up to this many non-finite batches without updating weights")
    parser.add_argument("--save_dir", type=str, default="./saved_csig")
    parser.add_argument("--save_name", type=str, default="dinomaly_csig_vitb_uni")
    args = parser.parse_args()
    train(args)
