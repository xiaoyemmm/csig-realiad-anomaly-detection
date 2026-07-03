#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/autodl-tmp/tianchi_csig_iad}"
if [[ -x /root/miniconda3/bin/python ]]; then
  PYTHON="${PYTHON:-/root/miniconda3/bin/python}"
else
  PYTHON="${PYTHON:-python}"
fi

TRAIN_ROOT="${TRAIN_ROOT:-$ROOT/data/extracted/Train/Train}"
TEST_ROOT="${TEST_ROOT:-$ROOT/data/extracted/Test_A/Test_A}"
RUN_NAME="${RUN_NAME:-dinov2_vitb14_s768_gauto_layers5-11_coreset_m8192}"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/$RUN_NAME}"
RAW_ZIP="${RAW_ZIP:-$ROOT/submissions/submission_${RUN_NAME}_raw.zip}"
FUSED_ZIP="${FUSED_ZIP:-$ROOT/submissions/submission_${RUN_NAME}_old99score.zip}"
FINAL_ZIP="${FINAL_ZIP:-$ROOT/submissions/submission_${RUN_NAME}_old99score_softgate_zb010_fa035.zip}"
SCORE_SOURCE="${SCORE_SOURCE:-$ROOT/submissions/submission_softgate_zb010_fa035.zip}"
MEMORY_DIR="${MEMORY_DIR:-$OUT_DIR/memory}"
RAW_DISTANCES_DIR="${RAW_DISTANCES_DIR:-$OUT_DIR/raw_distances}"
GPU_MONITOR_LOG="${GPU_MONITOR_LOG:-$ROOT/logs/${RUN_NAME}.gpu_util.csv}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-16}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_CUDNN_V8_API_ENABLED="${TORCH_CUDNN_V8_API_ENABLED:-1}"
export NVIDIA_TF32_OVERRIDE="${NVIDIA_TF32_OVERRIDE:-1}"

cd "$ROOT"
mkdir -p outputs submissions logs "$OUT_DIR"

echo "══════════════════════════════════════════════════════════════"
echo "DINOv2 PatchCore 768px A-board candidate"
echo "══════════════════════════════════════════════════════════════"
date '+%F %T %Z'
"$PYTHON" --version
nvidia-smi || true
echo "ROOT=$ROOT"
echo "TRAIN_ROOT=$TRAIN_ROOT"
echo "TEST_ROOT=$TEST_ROOT"
echo "RUN_NAME=$RUN_NAME"
echo "OUT_DIR=$OUT_DIR"
echo "SCORE_SOURCE=$SCORE_SOURCE"

if [[ ! -f "$SCORE_SOURCE" && ! -f "$SCORE_SOURCE/submission.csv" ]]; then
  echo "Missing SCORE_SOURCE: $SCORE_SOURCE" >&2
  exit 2
fi
if [[ ! -d "$TRAIN_ROOT" || ! -d "$TEST_ROOT" ]]; then
  echo "Missing train/test root" >&2
  exit 2
fi

find "$TRAIN_ROOT" -mindepth 2 -maxdepth 2 -type d | wc -l | awk '{print "train_samples="$1}'
find "$TEST_ROOT" -mindepth 2 -maxdepth 2 -type d | wc -l | awk '{print "test_samples="$1}'

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
    --format=csv -l 30 > "$GPU_MONITOR_LOG" 2>/dev/null &
  GPU_MONITOR_PID=$!
  trap 'kill "$GPU_MONITOR_PID" >/dev/null 2>&1 || true' EXIT
fi

echo ""
echo "[1/5] Run 768px DINOv2 PatchCore"
"$PYTHON" code/dinov2_patchcore.py \
  --train-root "$TRAIN_ROOT" \
  --test-root "$TEST_ROOT" \
  --output-dir "$OUT_DIR" \
  --zip-path "$RAW_ZIP" \
  --model "${MODEL:-dinov2_vitb14}" \
  --device cuda \
  --threads "${THREADS:-16}" \
  --model-size "${MODEL_SIZE:-768}" \
  --patch-grid "${PATCH_GRID:-auto}" \
  --feature-layers "${FEATURE_LAYERS:-5,11}" \
  --multi-scales "${MULTI_SCALES:-1.0}" \
  --memory-selection rp_coreset \
  --coreset-proj-dim "${CORESET_PROJ_DIM:-32}" \
  --coreset-buckets "${CORESET_BUCKETS:-512}" \
  --max-patches-per-view "${MAX_PATCHES_PER_VIEW:-8192}" \
  --distance-chunk "${DISTANCE_CHUNK:-1024}" \
  --score-scale 0.5 \
  --score-percentile "${SCORE_PERCENTILE:-99.5}" \
  --max-score-weight "${MAX_SCORE_WEIGHT:-0.35}" \
  --top1-weight "${TOP1_WEIGHT:-0.70}" \
  --top2-weight "${TOP2_WEIGHT:-0.20}" \
  --patch-blur "${PATCH_BLUR:-0.6}" \
  --output-blur "${OUTPUT_BLUR:-1.6}" \
  --memory-dir "$MEMORY_DIR" \
  --save-dist-stats \
  --heatmap-normalization global \
  --global-heatmap-scale "${GLOBAL_HEATMAP_SCALE:-1.5}" \
  --global-heatmap-baseline "${GLOBAL_HEATMAP_BASELINE:-0.5}" \
  --save-raw-distances \
  --raw-distances-dir "$RAW_DISTANCES_DIR" \
  ${TTA:+--tta} \
  --tta-ops "${TTA_OPS:-hflip,rot180}" \
  2>&1 | tee "logs/${RUN_NAME}.log"

echo ""
echo "[2/5] Validate raw DINOv2 zip"
"$PYTHON" code/validate_submission.py "$RAW_ZIP" 2>&1 | tee "logs/${RUN_NAME}.raw.validate.log"

echo ""
echo "[3/5] Fuse current-best image scores + 768px masks"
"$PYTHON" code/score_mask_fusion.py \
  --score-source "$SCORE_SOURCE" \
  --mask-source "$OUT_DIR" \
  --output-dir "$OUT_DIR/old99_score_fused" \
  --zip-path "$FUSED_ZIP"
"$PYTHON" code/validate_submission.py "$FUSED_ZIP" 2>&1 | tee "logs/${RUN_NAME}.fused.validate.log"

echo ""
echo "[4/5] Apply proven soft gate zb010/fa035"
"$PYTHON" code/soft_gate_masks.py \
  --source "$FUSED_ZIP" \
  --output-dir "$OUT_DIR/old99_score_fused_softgate_zb010_fa035" \
  --zip-path "$FINAL_ZIP" \
  --zero-below 0.10 \
  --full-above 0.35 \
  --gamma 1.0
"$PYTHON" code/validate_submission.py "$FINAL_ZIP" 2>&1 | tee "logs/${RUN_NAME}.final.validate.log"

echo ""
echo "[5/5] Summary"
ls -lh "$RAW_ZIP" "$FUSED_ZIP" "$FINAL_ZIP"
echo "GPU monitor: $GPU_MONITOR_LOG"
echo "Final candidate: $FINAL_ZIP"
