#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/autodl-tmp/tianchi_csig_iad}"
DINOMALY_REPO="${DINOMALY_REPO:-$ROOT/work_90plus/repos/Dinomaly}"
PYTHON="${PYTHON:-python}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  if [[ -x /root/miniconda3/bin/python ]]; then
    PYTHON=/root/miniconda3/bin/python
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON=python3
  fi
fi
RUN_NAME="${RUN_NAME:-dinomaly_vitb_uni_a_full50k}"
TRAIN_ROOT="${TRAIN_ROOT:-}"
TEST_ROOT="${TEST_ROOT:-}"
ENCODER="${ENCODER:-${MODEL:-dinov2reg_vit_base_14}}"
TOTAL_ITERS="${TOTAL_ITERS:-50000}"
BATCH_SIZE="${BATCH_SIZE:-16}"
INFER_BATCH_SIZE="${INFER_BATCH_SIZE:-32}"
LR="${LR:-2e-3}"
NUM_WORKERS="${NUM_WORKERS:-12}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-6}"
INFER_NUM_WORKERS="${INFER_NUM_WORKERS:-0}"
INFER_PREFETCH_FACTOR="${INFER_PREFETCH_FACTOR:-2}"
NO_AMP="${NO_AMP:-0}"
INFER_NO_AMP="${INFER_NO_AMP:-1}"
AMP_DTYPE="${AMP_DTYPE:-fp16}"
SEG_BLEND_ALPHA="${SEG_BLEND_ALPHA:-1.0}"
SAVE_EVERY="${SAVE_EVERY:-10000}"
MAX_NONFINITE_STEPS="${MAX_NONFINITE_STEPS:-0}"
SAVE_DIR="${SAVE_DIR:-$ROOT/outputs/checkpoints}"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/$RUN_NAME}"
ZIP_PATH="${ZIP_PATH:-$ROOT/submissions/submission_${RUN_NAME}.zip}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-12}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_CUDNN_V8_API_ENABLED="${TORCH_CUDNN_V8_API_ENABLED:-1}"

cd "$ROOT"
mkdir -p outputs submissions logs "$SAVE_DIR"

if [[ -z "$TRAIN_ROOT" ]]; then
  for candidate in \
    "$ROOT/data/cache_512_png/extracted/Train/Train" \
    "$ROOT/data/extracted/Train/Train" \
    "/root/autodl-tmp/tianchi_csig_iad_dinov2_boost/data/cache_512_png/extracted/Train/Train"; do
    if [[ -d "$candidate" ]] && [[ "$(find "$candidate" -mindepth 2 -maxdepth 2 -type d | wc -l)" -gt 0 ]]; then
      TRAIN_ROOT="$candidate"
      break
    fi
  done
fi
if [[ -z "$TEST_ROOT" ]]; then
  for candidate in \
    "$ROOT/data/cache_512_png/extracted/Test_A/Test_A" \
    "$ROOT/data/extracted/Test_A/Test_A" \
    "/root/autodl-tmp/tianchi_csig_iad_dinov2_boost/data/cache_512_png/extracted/Test_A/Test_A"; do
    if [[ -d "$candidate" ]] && [[ "$(find "$candidate" -mindepth 2 -maxdepth 2 -type d | wc -l)" -gt 0 ]]; then
      TEST_ROOT="$candidate"
      break
    fi
  done
fi
if [[ -z "$TRAIN_ROOT" || -z "$TEST_ROOT" ]]; then
  echo "Could not find non-empty TRAIN_ROOT/TEST_ROOT. Set them explicitly." >&2
  exit 2
fi

if [[ ! -d "$DINOMALY_REPO" ]]; then
  mkdir -p "$(dirname "$DINOMALY_REPO")"
  git clone --depth 1 https://github.com/guojiajeremy/Dinomaly "$DINOMALY_REPO"
fi

cp code/dinomaly/csig_dataset.py "$DINOMALY_REPO/"
cp code/dinomaly/csig_norm_utils.py "$DINOMALY_REPO/"
cp code/dinomaly/csig_pseudo_seg.py "$DINOMALY_REPO/"
cp code/dinomaly/csig_train_uni.py "$DINOMALY_REPO/"
cp code/dinomaly/csig_infer_submission.py "$DINOMALY_REPO/"

echo "[1/4] Environment"
date '+%F %T %Z'
"$PYTHON" --version
nvidia-smi || true
find "$TRAIN_ROOT" -mindepth 2 -maxdepth 2 -type d | wc -l | awk '{print "train_samples="$1}'
find "$TEST_ROOT" -mindepth 2 -maxdepth 2 -type d | wc -l | awk '{print "test_samples="$1}'

AMP_FLAG=()
if [[ "$NO_AMP" == "1" ]]; then
  AMP_FLAG+=(--no-amp)
fi
INFER_AMP_FLAG=()
if [[ "$INFER_NO_AMP" == "1" ]]; then
  INFER_AMP_FLAG+=(--no-amp)
fi

echo "[2/4] Train Dinomaly A-board: $RUN_NAME"
cd "$DINOMALY_REPO"
"$PYTHON" csig_train_uni.py \
  --data_path "$TRAIN_ROOT" \
  --encoder "$ENCODER" \
  --total_iters "$TOTAL_ITERS" \
  --batch_size "$BATCH_SIZE" \
  --lr "$LR" \
  --num_workers "$NUM_WORKERS" \
  --prefetch_factor "$PREFETCH_FACTOR" \
  --amp-dtype "$AMP_DTYPE" \
  --save_every "$SAVE_EVERY" \
  --max_nonfinite_steps "$MAX_NONFINITE_STEPS" \
  "${AMP_FLAG[@]}" \
  --save_dir "$SAVE_DIR" \
  --save_name "$RUN_NAME" \
  2>&1 | tee "$ROOT/logs/${RUN_NAME}.train.log"

echo "[3/4] Infer and zip Dinomaly A-board"
"$PYTHON" csig_infer_submission.py \
  --data_path "$TEST_ROOT" \
  --ckpt "$SAVE_DIR/$RUN_NAME/model.pth" \
  --encoder "$ENCODER" \
  --batch_size "$INFER_BATCH_SIZE" \
  --num_workers "$INFER_NUM_WORKERS" \
  --prefetch_factor "$INFER_PREFETCH_FACTOR" \
  "${INFER_AMP_FLAG[@]}" \
  --seg-blend-alpha "$SEG_BLEND_ALPHA" \
  --out_dir "$OUT_DIR" \
  --zip_path "$ZIP_PATH" \
  2>&1 | tee "$ROOT/logs/${RUN_NAME}.infer.log"

echo "[4/4] Validate"
cd "$ROOT"
"$PYTHON" code/validate_submission.py "$ZIP_PATH" 2>&1 | tee "logs/${RUN_NAME}.validate.log"
ls -lh "$ZIP_PATH"
