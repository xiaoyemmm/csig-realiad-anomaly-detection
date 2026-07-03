#!/usr/bin/env bash
set -euo pipefail

BASE=${BASE:-/root/tianchi_csig_iad_dinov2_boost}
DATA_BASE=${DATA_BASE:-/root/tianchi_csig_iad}
CACHE_EXTRACTED_ROOT=${CACHE_EXTRACTED_ROOT:-$DATA_BASE/data/cache_512_png/extracted}
TRAIN_ROOT=${TRAIN_ROOT:-$CACHE_EXTRACTED_ROOT/Train/Train}
TEST_ROOT=${TEST_ROOT:-$CACHE_EXTRACTED_ROOT/Test_A/Test_A}
MODEL=${MODEL:-dinov2_vitb14}
MAX_PATCHES=${MAX_PATCHES:-8192}
DISTANCE_CHUNK=${DISTANCE_CHUNK:-512}
SCORE_SCALE=${SCORE_SCALE:-0.5}
RUN_NAME=${RUN_NAME:-dinov2_${MODEL}_m${MAX_PATCHES}}

cd "$BASE"
mkdir -p outputs submissions logs

python - <<'PY'
import torch
print('torch', torch.__version__)
print('cuda', torch.cuda.is_available())
print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')
PY

python code/dinov2_patchcore.py \
  --train-root "$TRAIN_ROOT" \
  --test-root "$TEST_ROOT" \
  --device cuda \
  --model "$MODEL" \
  --max-patches-per-view "$MAX_PATCHES" \
  --distance-chunk "$DISTANCE_CHUNK" \
  --score-scale "$SCORE_SCALE" \
  --view-weights configs/dinov2_view_weights_uniform.json \
  --class-weights configs/dinov2_class_weights_template.json \
  --output-dir "outputs/$RUN_NAME" \
  --zip-path "submissions/submission_${RUN_NAME}.zip" \
  2>&1 | tee "logs/${RUN_NAME}.log"

python code/validate_submission.py "submissions/submission_${RUN_NAME}.zip"
