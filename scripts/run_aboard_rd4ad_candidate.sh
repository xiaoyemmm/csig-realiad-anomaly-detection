#!/usr/bin/env bash
# ReverseDistillation (RD4AD) per-class A-board candidate.
# Teacher-student architecture: anomaly map = ||teacher_feat - student_feat||
# Normal patches → student reproduces teacher well → near-zero map
# Defect patches → student fails → high map
# This gives SPARSE focused maps → good P-AP without global norm tricks.
#
# Usage:
#   bash scripts/run_aboard_rd4ad_candidate.sh
#
# Required: pip install anomalib>=1.2

set -euo pipefail

ROOT="${ROOT:-/root/autodl-tmp/tianchi_csig_iad}"
PYTHON="${PYTHON:-python}"
TRAIN_ROOT="${TRAIN_ROOT:-$ROOT/data/extracted/Train/Train}"
TEST_ROOT="${TEST_ROOT:-$ROOT/data/extracted/Test_A/Test_A}"
OLD99_ZIP="${OLD99_ZIP:-$ROOT/submissions/submission_scoreonly_old99_dinov2_1.zip}"
RUN_NAME="${RUN_NAME:-rd4ad_vitb_a_full}"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/$RUN_NAME}"
FINAL_ZIP="${FINAL_ZIP:-$ROOT/submissions/submission_${RUN_NAME}_old99score.zip}"
MAX_STEPS="${MAX_STEPS:-2000}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-0}"
SMOKE_CLASSES="${SMOKE_CLASSES:-0}"

cd "$ROOT"
mkdir -p outputs submissions logs

echo "[preflight] $(date '+%F %T')"
"$PYTHON" --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU"

echo "[1/3] Run RD4AD per-class"
"$PYTHON" code/rd4ad_csig_candidate.py \
  --train-root "$TRAIN_ROOT" \
  --test-root "$TEST_ROOT" \
  --score-source "$OLD99_ZIP" \
  --output-dir "$OUT_DIR" \
  --zip-path "$OUT_DIR/raw.zip" \
  --max-steps "$MAX_STEPS" \
  --image-size "$IMAGE_SIZE" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --smoke-classes "$SMOKE_CLASSES" \
  2>&1 | tee "logs/${RUN_NAME}.log"

echo "[2/3] Validate"
"$PYTHON" code/validate_submission.py "$OUT_DIR/raw.zip" 2>&1 | tee "logs/${RUN_NAME}.validate.log"

echo "[3/3] Build old99-score + RD4AD-mask fusion"
"$PYTHON" code/score_mask_fusion.py \
  --score-source "$OLD99_ZIP" \
  --mask-source "$OUT_DIR" \
  --output-dir "$OUT_DIR/old99_fused" \
  --zip-path "$FINAL_ZIP"

"$PYTHON" code/validate_submission.py "$FINAL_ZIP"
ls -lh "$FINAL_ZIP"
echo "Done: $FINAL_ZIP"
