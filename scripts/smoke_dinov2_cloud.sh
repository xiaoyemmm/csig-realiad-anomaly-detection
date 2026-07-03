#!/usr/bin/env bash
set -euo pipefail

BASE=${BASE:-/root/tianchi_csig_iad_dinov2_boost}
DATA_BASE=${DATA_BASE:-/root/tianchi_csig_iad}
CACHE_EXTRACTED_ROOT=${CACHE_EXTRACTED_ROOT:-$DATA_BASE/data/cache_512_png/extracted}
TRAIN_ROOT=${TRAIN_ROOT:-$CACHE_EXTRACTED_ROOT/Train/Train}
TEST_ROOT=${TEST_ROOT:-$CACHE_EXTRACTED_ROOT/Test_A/Test_A}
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
  --model dinov2_vits14 \
  --max-patches-per-view 512 \
  --limit-classes 1 \
  --limit-train-samples 2 \
  --limit-test-samples 1 \
  --output-dir outputs/dinov2_smoke \
  --zip-path submissions/submission_dinov2_smoke.zip \
  2>&1 | tee logs/dinov2_smoke.log

python code/validate_submission.py submissions/submission_dinov2_smoke.zip --expected-samples 1 --expected-masks 5
