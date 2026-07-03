#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/autodl-tmp/tianchi_csig_iad}"
PYTHON="${PYTHON:-python}"
TRAIN_ROOT="${TRAIN_ROOT:-$ROOT/data/extracted/Train/Train}"
OUT="${OUT:-$ROOT/outputs/proxy_dinov2_real_full}"

cd "$ROOT"
mkdir -p "$OUT" logs

echo "[1/4] Build A-board seen proxy split"
"$PYTHON" code/proxy_holdout_split.py \
  --protocol aboard_seen \
  --train-root "$TRAIN_ROOT" \
  --seed 20260630 \
  --output-json "$OUT/seen_split.json" \
  --output-csv "$OUT/seen_split.csv"

echo "[2/4] Build pseudo anomaly proxy dataset"
"$PYTHON" code/pseudo_defect_dataset.py \
  --train-root "$TRAIN_ROOT" \
  --split-json "$OUT/seen_split.json" \
  --output-root "$OUT/pseudo_dataset" \
  --max-samples-per-class "${MAX_SAMPLES_PER_CLASS:-5}" \
  --variants-per-view "${VARIANTS_PER_VIEW:-1}" \
  --seed 20260630

echo "[3/4] Run DINOv2 PatchCore on proxy images"
"$PYTHON" code/proxy_dinov2_runner.py \
  --manifest "$OUT/pseudo_dataset/manifest.csv" \
  --dataset-root "$OUT/pseudo_dataset" \
  --train-root "$TRAIN_ROOT" \
  --proxy-test-root "$OUT/proxy_test_root" \
  --dinov2-output "$OUT/dinov2_proxy_pred" \
  --adapted-output "$OUT/dinov2_proxy_adapted" \
  --metrics-csv "$OUT/dinov2_proxy_metrics.csv" \
  --name "dinov2_vitb_global_proxy" \
  --model "${MODEL:-dinov2_vitb14}" \
  --device cuda \
  --threads "${THREADS:-12}" \
  --feature-layers "${FEATURE_LAYERS:-5,11}" \
  --multi-scales "${MULTI_SCALES:-0.75,1.0}" \
  --model-size "${MODEL_SIZE:-448}" \
  --patch-grid "${PATCH_GRID:-32}" \
  --max-patches-per-view "${MAX_PATCHES_PER_VIEW:-8192}" \
  --distance-chunk "${DISTANCE_CHUNK:-128}" \
  --memory-selection rp_coreset \
  --coreset-proj-dim 32 \
  --coreset-buckets 512 \
  --memory-dir "$OUT/memory" \
  --patch-blur "${PATCH_BLUR:-0.6}" \
  --output-blur "${OUTPUT_BLUR:-1.6}" \
  --score-percentile 99.5 \
  --max-score-weight 0.35 \
  --top1-weight 0.70 \
  --top2-weight 0.20 \
  --score-scale 0.5 \
  --heatmap-normalization global \
  --global-heatmap-scale "${GLOBAL_HEATMAP_SCALE:-1.5}" \
  --global-heatmap-baseline "${GLOBAL_HEATMAP_BASELINE:-0.5}" \
  --max-pixels-per-image "${MAX_PIXELS_PER_IMAGE:-20000}" \
  --tta \
  --tta-ops hflip,rot180 \
  2>&1 | tee "logs/proxy_dinov2_real_full.log"

echo "[4/4] Metrics"
cat "$OUT/dinov2_proxy_metrics.csv"
