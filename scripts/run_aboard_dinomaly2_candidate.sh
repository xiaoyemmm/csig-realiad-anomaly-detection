#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/autodl-tmp/tianchi_csig_iad}"
DINOMALY2_REPO="${DINOMALY2_REPO:-$ROOT/work_90plus/repos/Dinomaly2}"
PYTHON="${PYTHON:-python}"
RUN_NAME="${RUN_NAME:-dinomaly2_vitb_a_full50k}"
TRAIN_ROOT="${TRAIN_ROOT:-$ROOT/data/extracted/Train/Train}"
TEST_ROOT="${TEST_ROOT:-$ROOT/data/extracted/Test_A/Test_A}"
ENCODER="${ENCODER:-dinov2reg_vit_base_14}"
TOTAL_ITERS="${TOTAL_ITERS:-50000}"
BATCH_SIZE="${BATCH_SIZE:-24}"
INFER_BATCH_SIZE="${INFER_BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-12}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-6}"
NO_AMP="${NO_AMP:-1}"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/$RUN_NAME}"
ZIP_PATH="${ZIP_PATH:-$ROOT/submissions/submission_${RUN_NAME}.zip}"
CKPT="${CKPT:-$ROOT/outputs/checkpoints/$RUN_NAME/model.pth}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-12}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_CUDNN_V8_API_ENABLED="${TORCH_CUDNN_V8_API_ENABLED:-1}"

cd "$ROOT"
mkdir -p outputs submissions logs "$(dirname "$CKPT")"

if [[ ! -d "$DINOMALY2_REPO" ]]; then
  mkdir -p "$(dirname "$DINOMALY2_REPO")"
  git clone --depth 1 https://github.com/guojiajeremy/Dinomaly2 "$DINOMALY2_REPO"
fi

cp code/dinomaly2/csig_dinomaly2_candidate.py "$DINOMALY2_REPO/"

AMP_FLAG=()
if [[ "$NO_AMP" == "1" ]]; then
  AMP_FLAG+=(--no-amp)
else
  AMP_FLAG+=(--amp)
fi

echo "[1/3] Environment"
date '+%F %T %Z'
"$PYTHON" --version
nvidia-smi || true
find "$TRAIN_ROOT" -mindepth 2 -maxdepth 2 -type d | wc -l | awk '{print "train_samples="$1}'
find "$TEST_ROOT" -mindepth 2 -maxdepth 2 -type d | wc -l | awk '{print "test_samples="$1}'

echo "[2/3] Train+infer Dinomaly2 A-board: $RUN_NAME"
cd "$DINOMALY2_REPO"
"$PYTHON" csig_dinomaly2_candidate.py \
  --train-root "$TRAIN_ROOT" \
  --test-root "$TEST_ROOT" \
  --out-dir "$OUT_DIR" \
  --zip-path "$ZIP_PATH" \
  --ckpt "$CKPT" \
  --encoder "$ENCODER" \
  --total-iters "$TOTAL_ITERS" \
  --batch-size "$BATCH_SIZE" \
  --infer-batch-size "$INFER_BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --prefetch-factor "$PREFETCH_FACTOR" \
  "${AMP_FLAG[@]}" \
  2>&1 | tee "$ROOT/logs/${RUN_NAME}.train_infer.log"

echo "[3/3] Validate"
cd "$ROOT"
"$PYTHON" code/validate_submission.py "$ZIP_PATH" 2>&1 | tee "logs/${RUN_NAME}.validate.log"
ls -lh "$ZIP_PATH"
