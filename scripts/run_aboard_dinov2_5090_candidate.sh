#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/autodl-tmp/tianchi_csig_iad}"
PYTHON="${PYTHON:-python}"
RUN_NAME="${RUN_NAME:-dinov2_vitb14_s448_g32_layers5-11_scales075-1_coreset_m8192_tta}"
TRAIN_ROOT="${TRAIN_ROOT:-$ROOT/data/extracted/Train/Train}"
TEST_ROOT="${TEST_ROOT:-$ROOT/data/extracted/Test_A/Test_A}"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/$RUN_NAME}"
ZIP_PATH="${ZIP_PATH:-$ROOT/submissions/submission_${RUN_NAME}.zip}"
MEMORY_DIR="${MEMORY_DIR:-$OUT_DIR/memory}"
RAW_DISTANCES_DIR="${RAW_DISTANCES_DIR:-$OUT_DIR/raw_distances}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-12}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-12}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_CUDNN_V8_API_ENABLED="${TORCH_CUDNN_V8_API_ENABLED:-1}"

cd "$ROOT"
mkdir -p outputs submissions logs

echo "[1/4] Environment"
date '+%F %T %Z'
"$PYTHON" --version
nvidia-smi || true
echo "TRAIN_ROOT=$TRAIN_ROOT"
echo "TEST_ROOT=$TEST_ROOT"
find "$TRAIN_ROOT" -mindepth 2 -maxdepth 2 -type d | wc -l | awk '{print "train_samples="$1}'
find "$TEST_ROOT" -mindepth 2 -maxdepth 2 -type d | wc -l | awk '{print "test_samples="$1}'

echo "[2/4] Run A-board DINOv2 candidate: $RUN_NAME"
"$PYTHON" code/dinov2_patchcore.py \
  --train-root "$TRAIN_ROOT" \
  --test-root "$TEST_ROOT" \
  --output-dir "$OUT_DIR" \
  --zip-path "$ZIP_PATH" \
  --model dinov2_vitb14 \
  --device cuda \
  --threads 12 \
  --model-size 448 \
  --patch-grid 32 \
  --feature-layers 5,11 \
  --multi-scales 0.75,1.0 \
  --memory-selection rp_coreset \
  --coreset-proj-dim 32 \
  --coreset-buckets 512 \
  --max-patches-per-view 8192 \
  --distance-chunk 128 \
  --score-scale 0.5 \
  --score-percentile 99.5 \
  --max-score-weight 0.35 \
  --top1-weight 0.70 \
  --top2-weight 0.20 \
  --patch-blur 0.6 \
  --output-blur 1.6 \
  --memory-dir "$MEMORY_DIR" \
  --save-dist-stats \
  --global-heatmap-scale "${GLOBAL_HEATMAP_SCALE:-1.5}" \
  --global-heatmap-baseline "${GLOBAL_HEATMAP_BASELINE:-0.5}" \
  --save-raw-distances \
  --raw-distances-dir "$RAW_DISTANCES_DIR" \
  --tta \
  --tta-ops hflip,rot180 \
  2>&1 | tee "logs/${RUN_NAME}.log"

echo "[3/4] Validate"
"$PYTHON" code/validate_submission.py "$ZIP_PATH" 2>&1 | tee "logs/${RUN_NAME}.validate.log"

echo "[4/4] Summary"
ls -lh "$ZIP_PATH"
"$PYTHON" - "$OUT_DIR/submission.csv" <<'PY'
import csv, statistics, sys
from pathlib import Path

path = Path(sys.argv[1])
vals = [float(r["anomaly_score"]) for r in csv.DictReader(path.open("r", encoding="utf-8-sig", newline=""))]
print(f"scores n={len(vals)} mean={statistics.mean(vals):.6f} std={statistics.stdev(vals):.6f} min={min(vals):.6f} p50={statistics.median(vals):.6f} max={max(vals):.6f}")
PY
