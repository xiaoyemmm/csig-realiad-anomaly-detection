#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/autodl-tmp/tianchi_csig_iad}"
PYTHON="${PYTHON:-python}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  if [[ -x /root/miniconda3/bin/python ]]; then
    PYTHON=/root/miniconda3/bin/python
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON=python3
  fi
fi

RUN_NAME="${RUN_NAME:-efficientad_csig_smoke}"
TRAIN_ROOT="${TRAIN_ROOT:-}"
TEST_ROOT="${TEST_ROOT:-}"
SCORE_SOURCE="${SCORE_SOURCE:-$ROOT/submissions/submission_scoreonly_old99_dinov2_1.zip}"
SMOKE_CLASSES="${SMOKE_CLASSES:-1}"
MAX_STEPS="${MAX_STEPS:-50}"
IMAGE_SIZE="${IMAGE_SIZE:-256}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MASK_HI_PERCENTILE="${MASK_HI_PERCENTILE:-99.5}"
MASK_GAMMA="${MASK_GAMMA:-1.0}"
GLOBAL_HI_MULTIPLIER="${GLOBAL_HI_MULTIPLIER:-8.0}"
NORMAL_SCORE_THRESHOLD="${NORMAL_SCORE_THRESHOLD:--1000000000.0}"
WORK_DIR="${WORK_DIR:-$ROOT/outputs/${RUN_NAME}_work}"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/$RUN_NAME}"
ZIP_PATH="${ZIP_PATH:-$ROOT/submissions/submission_${RUN_NAME}.zip}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

cd "$ROOT"
mkdir -p outputs submissions logs "$WORK_DIR"

if [[ -z "$TRAIN_ROOT" ]]; then
  for candidate in \
    "$ROOT/data/cache_512_png/extracted/Train/Train" \
    "$ROOT/data/extracted/Train/Train"; do
    if [[ -d "$candidate" ]] && [[ "$(find "$candidate" -mindepth 2 -maxdepth 2 -type d | wc -l)" -gt 0 ]]; then
      TRAIN_ROOT="$candidate"
      break
    fi
  done
fi
if [[ -z "$TEST_ROOT" ]]; then
  for candidate in \
    "$ROOT/data/cache_512_png/extracted/Test_A/Test_A" \
    "$ROOT/data/extracted/Test_A/Test_A"; do
    if [[ -d "$candidate" ]] && [[ "$(find "$candidate" -mindepth 2 -maxdepth 2 -type d | wc -l)" -gt 0 ]]; then
      TEST_ROOT="$candidate"
      break
    fi
  done
fi
if [[ -z "$TRAIN_ROOT" || -z "$TEST_ROOT" ]]; then
  echo "Could not find TRAIN_ROOT/TEST_ROOT. Set them explicitly." >&2
  exit 2
fi
if [[ ! -f "$SCORE_SOURCE" ]]; then
  echo "Missing SCORE_SOURCE: $SCORE_SOURCE" >&2
  exit 2
fi

echo "[1/4] Environment"
date '+%F %T %Z'
"$PYTHON" --version
nvidia-smi || true
"$PYTHON" - <<'PY'
import anomalib
print("anomalib", getattr(anomalib, "__version__", "unknown"))
PY
find "$TRAIN_ROOT" -mindepth 2 -maxdepth 2 -type d | wc -l | awk '{print "train_samples="$1}'
find "$TEST_ROOT" -mindepth 2 -maxdepth 2 -type d | wc -l | awk '{print "test_samples="$1}'

echo "[2/4] Run EfficientAD CSIG candidate: $RUN_NAME"
"$PYTHON" code/efficientad_csig_candidate.py \
  --train-root "$TRAIN_ROOT" \
  --test-root "$TEST_ROOT" \
  --score-source "$SCORE_SOURCE" \
  --work-dir "$WORK_DIR" \
  --output-dir "$OUT_DIR" \
  --zip-path "$ZIP_PATH" \
  --smoke-classes "$SMOKE_CLASSES" \
  --max-steps "$MAX_STEPS" \
  --image-size "$IMAGE_SIZE" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --mask-hi-percentile "$MASK_HI_PERCENTILE" \
  --mask-gamma "$MASK_GAMMA" \
  --global-hi-multiplier "$GLOBAL_HI_MULTIPLIER" \
  --normal-score-threshold "$NORMAL_SCORE_THRESHOLD" \
  2>&1 | tee "logs/${RUN_NAME}.efficientad.log"

echo "[3/4] Validate"
"$PYTHON" code/validate_submission.py "$ZIP_PATH" 2>&1 | tee "logs/${RUN_NAME}.validate.log"

echo "[4/4] Summary"
ls -lh "$ZIP_PATH"
