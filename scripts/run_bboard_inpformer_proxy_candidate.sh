#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/autodl-tmp/tianchi_csig_iad}"
OUT_ROOT="${OUT_ROOT:-$ROOT/outputs/proxy_zero_shot}"
INP_REPO="${INP_REPO:-$ROOT/work_90plus/repos/INP-Former}"
PYTHON="${PYTHON:-python}"
RUN_NAME="${RUN_NAME:-inpformer_proxy_vitb_seen}"
ENCODER="${ENCODER:-dinov2reg_vit_base_14}"
INPUT_SIZE="${INPUT_SIZE:-448}"
CROP_SIZE="${CROP_SIZE:-392}"
INP_NUM="${INP_NUM:-6}"
EPOCHS="${EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-8}"
LR="${LR:-0.001}"
TOPK_FRAC="${TOPK_FRAC:-0.01}"
AMP="${AMP:-0}"
SKIP_PROXY_BUILD="${SKIP_PROXY_BUILD:-1}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_CUDNN_V8_API_ENABLED="${TORCH_CUDNN_V8_API_ENABLED:-1}"

cd "$ROOT"
mkdir -p "$OUT_ROOT/logs" "$OUT_ROOT/raw_outputs" "$OUT_ROOT/candidates" "$OUT_ROOT/checkpoints"

if [[ "$SKIP_PROXY_BUILD" != "1" ]]; then
  echo "[1/5] Build zero-shot proxy data"
  bash scripts/run_bboard_proxy_validation.sh 2>&1 | tee "$OUT_ROOT/logs/proxy_build_for_${RUN_NAME}.log"
else
  echo "[1/5] Skip proxy build"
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

if [[ ! -f "$INP_REPO/csig_inpformer_candidate.py" && -f "$ROOT/tmp/csig_inpformer_candidate.py" ]]; then
  cp "$ROOT/tmp/csig_inpformer_candidate.py" "$INP_REPO/csig_inpformer_candidate.py"
fi
if [[ ! -f "$INP_REPO/csig_inpformer_candidate.py" ]]; then
  echo "INP-Former candidate script not found: $INP_REPO/csig_inpformer_candidate.py" >&2
  exit 3
fi

RAW_OUT="$OUT_ROOT/raw_outputs/$RUN_NAME"
RAW_ZIP="$OUT_ROOT/raw_outputs/${RUN_NAME}.zip"
CKPT="$OUT_ROOT/checkpoints/$RUN_NAME/model.pth"
CANDIDATE_OUT="$OUT_ROOT/candidates/$RUN_NAME"
METRICS_CSV="$OUT_ROOT/proxy_metrics_${RUN_NAME}.csv"

AMP_FLAG=()
if [[ "$AMP" == "1" ]]; then
  AMP_FLAG+=(--amp)
fi

echo "[2/5] Environment"
cd "$INP_REPO"
"$PYTHON" --version
nvidia-smi || true

echo "[3/5] Train+infer INP-Former proxy candidate: $RUN_NAME"
"$PYTHON" csig_inpformer_candidate.py \
  --train-root "$SEEN_TRAIN" \
  --test-root "$PROXY_TEST" \
  --out-dir "$RAW_OUT" \
  --zip-path "$RAW_ZIP" \
  --ckpt "$CKPT" \
  --encoder "$ENCODER" \
  --input-size "$INPUT_SIZE" \
  --crop-size "$CROP_SIZE" \
  --inp-num "$INP_NUM" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --lr "$LR" \
  --topk-frac "$TOPK_FRAC" \
  "${AMP_FLAG[@]}" \
  2>&1 | tee "$OUT_ROOT/logs/train_infer_${RUN_NAME}.log"

cd "$ROOT"

echo "[4/5] Remap predictions to strict proxy coordinates"
"$PYTHON" code/proxy_csig_layout.py remap-predictions \
  --mapping-csv "$MAPPING_CSV" \
  --source-root "$RAW_OUT" \
  --output-root "$CANDIDATE_OUT" \
  2>&1 | tee "$OUT_ROOT/logs/remap_${RUN_NAME}.log"

echo "[5/5] Evaluate proxy candidate"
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
