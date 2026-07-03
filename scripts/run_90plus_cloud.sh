#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/data/tianchi_csig_iad}"
WORK_ROOT="${WORK_ROOT:-$ROOT/work_90plus}"
PYTHON="${PYTHON:-python}"
RUN_PREFLIGHT="${RUN_PREFLIGHT:-1}"
BUILD_RESIZE_CACHE="${BUILD_RESIZE_CACHE:-1}"
CACHE_SIZE="${CACHE_SIZE:-512}"
CACHE_WORKERS="${CACHE_WORKERS:-16}"
CACHE_EXTRACTED_ROOT="${CACHE_EXTRACTED_ROOT:-$ROOT/data/cache_${CACHE_SIZE}_png/extracted}"

resolve_data_root() {
  local explicit="${1:-}"
  local nested="$2"
  local flat="$3"
  if [[ -n "$explicit" ]]; then
    printf '%s\n' "$explicit"
  elif [[ -d "$nested" ]]; then
    printf '%s\n' "$nested"
  elif [[ -d "$flat" ]]; then
    printf '%s\n' "$flat"
  else
    printf '%s\n' "$nested"
  fi
}

TRAIN_ROOT="$(resolve_data_root "${TRAIN_ROOT:-}" "$ROOT/data/extracted/Train/Train" "$ROOT/data/extracted/Train")"
TEST_ROOT="$(resolve_data_root "${TEST_ROOT:-}" "$ROOT/data/extracted/Test_A/Test_A" "$ROOT/data/extracted/Test_A")"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_CUDNN_V8_API_ENABLED="${TORCH_CUDNN_V8_API_ENABLED:-1}"

mkdir -p "$WORK_ROOT"/{manifests,external_outputs,submissions,repos,logs}

echo "[1/7] Environment"
pwd
"$PYTHON" --version
nvidia-smi || true
echo "TRAIN_ROOT=$TRAIN_ROOT"
echo "TEST_ROOT=$TEST_ROOT"

echo "[2/7] Build/reuse ${CACHE_SIZE}px resize cache"
if [[ "$BUILD_RESIZE_CACHE" == "1" ]]; then
  "$PYTHON" "$ROOT/code/csig_resize_cache.py" \
    --extracted-root "$ROOT/data/extracted" \
    --output-extracted-root "$CACHE_EXTRACTED_ROOT" \
    --size "$CACHE_SIZE" \
    --workers "$CACHE_WORKERS" | tee "$WORK_ROOT/logs/resize_cache.log"
  TRAIN_ROOT="$(resolve_data_root "" "$CACHE_EXTRACTED_ROOT/Train/Train" "$CACHE_EXTRACTED_ROOT/Train")"
  TEST_ROOT="$(resolve_data_root "" "$CACHE_EXTRACTED_ROOT/Test_A/Test_A" "$CACHE_EXTRACTED_ROOT/Test_A")"
  echo "CACHE_TRAIN_ROOT=$TRAIN_ROOT"
  echo "CACHE_TEST_ROOT=$TEST_ROOT"
else
  echo "Skipped because BUILD_RESIZE_CACHE=$BUILD_RESIZE_CACHE"
fi

echo "[3/7] 5090 / CUDA / throughput preflight"
if [[ "$RUN_PREFLIGHT" == "1" ]]; then
  "$PYTHON" "$ROOT/code/gpu_preflight_5090.py" \
    --image-root "$TRAIN_ROOT" \
    --decode-limit "${DECODE_LIMIT:-256}" \
    --matmul-size "${MATMUL_SIZE:-4096}" \
    --steps "${MATMUL_STEPS:-20}" \
    --batch "${MATMUL_BATCH:-2}" | tee "$WORK_ROOT/logs/gpu_preflight.log"
else
  echo "Skipped because RUN_PREFLIGHT=$RUN_PREFLIGHT"
fi

echo "[4/7] Build CSIG manifests"
"$PYTHON" "$ROOT/code/csig_submission_adapters.py" manifest \
  --train-root "$TRAIN_ROOT" \
  --test-root "$TEST_ROOT" \
  --output-csv "$WORK_ROOT/manifests/test_views.csv"

cat > "$WORK_ROOT/README_NEXT.txt" <<EOF
Run target model inference so that its outputs land in one of these shapes:

1. Per-view anomaly maps:
   external_outputs/<method>/maps/<class>/<sample>/<view>.npy
   or .png/.jpg/.tif with the same layout.

2. Optional view scores:
   external_outputs/<method>/view_scores.csv
   columns: group_folder,view,score

Then convert to a Tianchi zip:

python code/csig_submission_adapters.py convert-maps --train-root "$TRAIN_ROOT" --test-root "$TEST_ROOT" --maps-root "work_90plus/external_outputs/METHOD/maps" --view-scores-csv "work_90plus/external_outputs/METHOD/view_scores.csv" --output-dir "work_90plus/submissions/METHOD" --zip-path "submissions/submission_METHOD.zip" --normal-score-threshold 0.05 --mask-keep-percentile 99

python code/validate_submission.py submissions/submission_METHOD.zip
EOF

echo "[5/7] Clone recommended repositories when network is available"
if [[ "${CLONE_REPOS:-1}" == "1" ]]; then
  if [[ ! -d "$WORK_ROOT/repos/INP-Former/.git" ]]; then
    git clone --depth 1 https://github.com/luow23/INP-Former "$WORK_ROOT/repos/INP-Former" || true
  fi
  if [[ ! -d "$WORK_ROOT/repos/Dinomaly/.git" ]]; then
    git clone --depth 1 https://github.com/guojiajeremy/Dinomaly "$WORK_ROOT/repos/Dinomaly" || true
  fi
  if [[ ! -d "$WORK_ROOT/repos/Dinomaly2/.git" ]]; then
    git clone --depth 1 https://github.com/guojiajeremy/Dinomaly2 "$WORK_ROOT/repos/Dinomaly2" || true
  fi
fi

echo "[6/7] Repository hints"
find "$WORK_ROOT/repos" -maxdepth 3 -iname '*csig*' -o -iname '*competitor*' -o -iname '*real*iad*' | sort || true

echo "[7/7] Ready"
echo "Manifest: $WORK_ROOT/manifests/test_views.csv"
echo "Resize cache log: $WORK_ROOT/logs/resize_cache.log"
echo "Preflight log: $WORK_ROOT/logs/gpu_preflight.log"
echo "Next: inspect $WORK_ROOT/README_NEXT.txt and run INP-Former/Dinomaly2 inference."
