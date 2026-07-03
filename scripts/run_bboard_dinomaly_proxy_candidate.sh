#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/autodl-tmp/tianchi_csig_iad}"
OUT_ROOT="${OUT_ROOT:-$ROOT/outputs/proxy_zero_shot}"
DINOMALY_REPO="${DINOMALY_REPO:-$ROOT/work_90plus/repos/Dinomaly}"
PYTHON="${PYTHON:-python}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  if [[ -x /root/miniconda3/bin/python ]]; then
    PYTHON=/root/miniconda3/bin/python
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON=python3
  fi
fi
RUN_NAME="${RUN_NAME:-dinomaly_proxy_vitb_seen}"
ENCODER="${ENCODER:-${MODEL:-dinov2reg_vit_base_14}}"
TOTAL_ITERS="${TOTAL_ITERS:-50000}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-12}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-4}"
IMAGE_SIZE="${IMAGE_SIZE:-448}"
CROP_SIZE="${CROP_SIZE:-392}"
NO_AMP="${NO_AMP:-1}"
SEG_BLEND_ALPHA="${SEG_BLEND_ALPHA:-1.0}"
SKIP_PROXY_BUILD="${SKIP_PROXY_BUILD:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_INFER="${SKIP_INFER:-0}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_CUDNN_V8_API_ENABLED="${TORCH_CUDNN_V8_API_ENABLED:-1}"

cd "$ROOT"
mkdir -p "$OUT_ROOT/logs" "$OUT_ROOT/raw_outputs" "$OUT_ROOT/candidates"

if [[ "$SKIP_PROXY_BUILD" != "1" ]]; then
  echo "[1/6] Build zero-shot proxy data"
  bash scripts/run_bboard_proxy_validation.sh 2>&1 | tee "$OUT_ROOT/logs/proxy_build_for_${RUN_NAME}.log"
else
  echo "[1/6] Skip proxy build"
fi

SEEN_TRAIN="$OUT_ROOT/seen_train_csig"
PROXY_TEST="$OUT_ROOT/proxy_test_csig"
MAPPING_CSV="$OUT_ROOT/proxy_test_mapping.csv"

for required in "$SEEN_TRAIN" "$PROXY_TEST" "$MAPPING_CSV"; do
  if [[ ! -e "$required" ]]; then
    echo "Missing required proxy artifact: $required" >&2
    exit 2
  fi
done

if [[ ! -d "$DINOMALY_REPO" ]]; then
  echo "Dinomaly repo not found: $DINOMALY_REPO" >&2
  echo "Clone it first, or set DINOMALY_REPO=/path/to/Dinomaly checkout." >&2
  exit 3
fi

echo "[2/6] Copy CSIG Dinomaly adapters into repo"
cp "$ROOT/code/dinomaly/csig_dataset.py" "$DINOMALY_REPO/csig_dataset.py"
cp "$ROOT/code/dinomaly/csig_norm_utils.py" "$DINOMALY_REPO/csig_norm_utils.py"
cp "$ROOT/code/dinomaly/csig_pseudo_seg.py" "$DINOMALY_REPO/csig_pseudo_seg.py"
cp "$ROOT/code/dinomaly/csig_train_uni.py" "$DINOMALY_REPO/csig_train_uni.py"
cp "$ROOT/code/dinomaly/csig_infer_submission.py" "$DINOMALY_REPO/csig_infer_submission.py"

cd "$DINOMALY_REPO"
"$PYTHON" --version
nvidia-smi || true

AMP_FLAG=()
if [[ "$NO_AMP" == "1" ]]; then
  AMP_FLAG+=(--no-amp)
fi

SAVE_DIR="$OUT_ROOT/checkpoints"
CKPT_PATH="$SAVE_DIR/$RUN_NAME/model.pth"
RAW_OUT="$OUT_ROOT/raw_outputs/$RUN_NAME"
RAW_ZIP="$OUT_ROOT/raw_outputs/${RUN_NAME}.zip"
CANDIDATE_OUT="$OUT_ROOT/candidates/$RUN_NAME"
METRICS_CSV="$OUT_ROOT/proxy_metrics_${RUN_NAME}.csv"

if [[ "$SKIP_TRAIN" != "1" ]]; then
  echo "[3/6] Train Dinomaly proxy candidate: $RUN_NAME"
  "$PYTHON" csig_train_uni.py \
    --data_path "$SEEN_TRAIN" \
    --encoder "$ENCODER" \
    --image_size "$IMAGE_SIZE" \
    --crop_size "$CROP_SIZE" \
    --total_iters "$TOTAL_ITERS" \
    --batch_size "$BATCH_SIZE" \
    --num_workers "$NUM_WORKERS" \
    --prefetch_factor "$PREFETCH_FACTOR" \
    "${AMP_FLAG[@]}" \
    --save_dir "$SAVE_DIR" \
    --save_name "$RUN_NAME" \
    2>&1 | tee "$OUT_ROOT/logs/train_${RUN_NAME}.log"
else
  echo "[3/6] Skip training; expect checkpoint at $CKPT_PATH"
fi

if [[ ! -f "$CKPT_PATH" ]]; then
  echo "Missing checkpoint: $CKPT_PATH" >&2
  exit 4
fi

if [[ "$SKIP_INFER" != "1" ]]; then
  echo "[4/6] Infer on proxy_test_csig"
  "$PYTHON" csig_infer_submission.py \
    --data_path "$PROXY_TEST" \
    --ckpt "$CKPT_PATH" \
    --encoder "$ENCODER" \
    --image_size "$IMAGE_SIZE" \
    --crop_size "$CROP_SIZE" \
    --batch_size "$BATCH_SIZE" \
    --num_workers "$NUM_WORKERS" \
    --prefetch_factor "$PREFETCH_FACTOR" \
    "${AMP_FLAG[@]}" \
    --seg-blend-alpha "$SEG_BLEND_ALPHA" \
    --out_dir "$RAW_OUT" \
    --zip_path "$RAW_ZIP" \
    2>&1 | tee "$OUT_ROOT/logs/infer_${RUN_NAME}.log"
else
  echo "[4/6] Skip inference; expect raw output at $RAW_OUT"
fi

cd "$ROOT"

echo "[5/6] Remap predictions to strict proxy coordinates"
"$PYTHON" code/proxy_csig_layout.py remap-predictions \
  --mapping-csv "$MAPPING_CSV" \
  --source-root "$RAW_OUT" \
  --output-root "$CANDIDATE_OUT" \
  2>&1 | tee "$OUT_ROOT/logs/remap_${RUN_NAME}.log"

echo "[6/6] Evaluate proxy candidate"
"$PYTHON" code/evaluate_proxy_masks.py \
  --manifest "$OUT_ROOT/pseudo_dataset/manifest.csv" \
  --dataset-root "$OUT_ROOT/pseudo_dataset" \
  --candidates "$CANDIDATE_OUT" \
  --names "$RUN_NAME" \
  --output-csv "$METRICS_CSV" \
  2>&1 | tee "$OUT_ROOT/logs/eval_${RUN_NAME}.log"

cat "$METRICS_CSV"
echo "Candidate output: $CANDIDATE_OUT"
echo "Metrics: $METRICS_CSV"
