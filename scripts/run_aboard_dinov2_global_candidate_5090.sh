#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/autodl-tmp/tianchi_csig_iad}"
PYTHON="${PYTHON:-python}"
TRAIN_ROOT="${TRAIN_ROOT:-$ROOT/data/extracted/Train/Train}"
TEST_ROOT="${TEST_ROOT:-$ROOT/data/extracted/Test_A/Test_A}"
RUN_NAME="${RUN_NAME:-dinov2_vitb_global_a_candidate}"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/$RUN_NAME}"
RAW_ZIP="${RAW_ZIP:-$ROOT/submissions/submission_${RUN_NAME}_raw.zip}"
FINAL_ZIP="${FINAL_ZIP:-$ROOT/submissions/submission_${RUN_NAME}_old99score.zip}"
OLD99_ZIP="${OLD99_ZIP:-$ROOT/submissions/submission_scoreonly_old99_dinov2_1.zip}"

cd "$ROOT"
mkdir -p outputs submissions logs

echo "[1/4] Run DINOv2 global-normalized A-board candidate"
"$PYTHON" code/dinov2_patchcore.py \
  --train-root "$TRAIN_ROOT" \
  --test-root "$TEST_ROOT" \
  --output-dir "$OUT_DIR" \
  --zip-path "$RAW_ZIP" \
  --model "${MODEL:-dinov2_vitb14}" \
  --device cuda \
  --threads "${THREADS:-12}" \
  --feature-layers "${FEATURE_LAYERS:-5,11}" \
  --multi-scales "${MULTI_SCALES:-0.75,1.0}" \
  --model-size "${MODEL_SIZE:-448}" \
  --patch-grid "${PATCH_GRID:-32}" \
  --memory-selection rp_coreset \
  --coreset-proj-dim 32 \
  --coreset-buckets 512 \
  --max-patches-per-view "${MAX_PATCHES_PER_VIEW:-8192}" \
  --distance-chunk "${DISTANCE_CHUNK:-128}" \
  --score-scale 0.5 \
  --score-percentile 99.5 \
  --max-score-weight 0.35 \
  --top1-weight 0.70 \
  --top2-weight 0.20 \
  --patch-blur "${PATCH_BLUR:-0.6}" \
  --output-blur "${OUTPUT_BLUR:-1.6}" \
  --memory-dir "$OUT_DIR/memory" \
  --save-dist-stats \
  --heatmap-normalization global \
  --global-heatmap-scale "${GLOBAL_HEATMAP_SCALE:-1.5}" \
  --global-heatmap-baseline "${GLOBAL_HEATMAP_BASELINE:-0.5}" \
  --save-raw-distances \
  --raw-distances-dir "$OUT_DIR/raw_distances" \
  --tta \
  --tta-ops hflip,rot180 \
  2>&1 | tee "logs/${RUN_NAME}.log"

echo "[2/4] Validate raw DINOv2"
"$PYTHON" code/validate_submission.py "$RAW_ZIP" | tee "logs/${RUN_NAME}.raw.validate.log"

echo "[3/4] Build old99-score + DINOv2-mask candidate"
"$PYTHON" code/score_mask_fusion.py \
  --score-source "$OLD99_ZIP" \
  --mask-source "$OUT_DIR" \
  --output-dir "$OUT_DIR/old99_score_fused" \
  --zip-path "$FINAL_ZIP"

echo "[4/4] Validate final"
"$PYTHON" code/validate_submission.py "$FINAL_ZIP" | tee "logs/${RUN_NAME}.final.validate.log"
ls -lh "$RAW_ZIP" "$FINAL_ZIP"
