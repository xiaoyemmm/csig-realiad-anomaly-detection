#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/autodl-tmp/tianchi_csig_iad}"
PYTHON="${PYTHON:-python}"
SCORE_SOURCE="${SCORE_SOURCE:-$ROOT/submissions/submission_scoreonly_old99_dinov2_1.zip}"
MASK_SOURCE="${MASK_SOURCE:-$ROOT/outputs/dinomaly2_vitb_a_full50k}"
RUN_NAME="${RUN_NAME:-fuse_old99_score_dinomaly2_mask_post}"
WORK_DIR="${WORK_DIR:-$ROOT/outputs/$RUN_NAME}"
ZIP_PATH="${ZIP_PATH:-$ROOT/submissions/submission_${RUN_NAME}.zip}"
RAW_FUSED_DIR="$WORK_DIR/raw_score_mask"
POST_DIR="$WORK_DIR/postprocessed"

cd "$ROOT"
mkdir -p outputs submissions logs "$WORK_DIR"

echo "[1/3] Score/mask separation"
"$PYTHON" code/score_mask_fusion.py \
  --score-source "$SCORE_SOURCE" \
  --mask-source "$MASK_SOURCE" \
  --output-dir "$RAW_FUSED_DIR" \
  --zip-path "$WORK_DIR/raw_score_mask.zip" \
  2>&1 | tee "logs/${RUN_NAME}.fuse.log"

echo "[2/3] View gate + morphology"
"$PYTHON" code/postprocess_submission_masks.py \
  --source "$RAW_FUSED_DIR" \
  --output-dir "$POST_DIR" \
  --zip-path "$ZIP_PATH" \
  --score-gate "${SCORE_GATE:-0.02}" \
  --view-gate-ratio "${VIEW_GATE_RATIO:-0.35}" \
  --min-component-area "${MIN_COMPONENT_AREA:-4}" \
  --open-kernel "${OPEN_KERNEL:-0}" \
  --close-kernel "${CLOSE_KERNEL:-3}" \
  --blur-sigma "${BLUR_SIGMA:-0.4}" \
  --gamma "${GAMMA:-0.85}" \
  2>&1 | tee "logs/${RUN_NAME}.post.log"

echo "[3/3] Validate"
"$PYTHON" code/validate_submission.py "$ZIP_PATH" 2>&1 | tee "logs/${RUN_NAME}.validate.log"
ls -lh "$ZIP_PATH"
