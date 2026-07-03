#!/usr/bin/env bash
set -euo pipefail

BASE="${BASE:-/root/autodl-tmp/tianchi_csig_iad}"
if [[ ! -d "$BASE" ]]; then
  BASE="$(pwd)"
fi

cd "$BASE"

TRAIN_ROOT="${TRAIN_ROOT:-$BASE/data/extracted/Train/Train}"
OUT_ROOT="${OUT_ROOT:-$BASE/outputs/proxy_aboard_seen}"
MAX_SAMPLES_PER_CLASS="${MAX_SAMPLES_PER_CLASS:-20}"
VARIANTS_PER_VIEW="${VARIANTS_PER_VIEW:-1}"
SEED="${SEED:-20260630}"
MAX_PIXELS_PER_IMAGE="${MAX_PIXELS_PER_IMAGE:-20000}"

mkdir -p "$OUT_ROOT"

echo "[1/4] Build seen-class A-board proxy split"
python code/proxy_holdout_split.py \
  --protocol aboard_seen \
  --train-root "$TRAIN_ROOT" \
  --seed "$SEED" \
  --output-json "$OUT_ROOT/seen_split.json" \
  --output-csv "$OUT_ROOT/seen_split.csv"

echo "[2/4] Build pseudo anomaly dataset over all seen classes"
python code/pseudo_defect_dataset.py \
  --train-root "$TRAIN_ROOT" \
  --split-json "$OUT_ROOT/seen_split.json" \
  --output-root "$OUT_ROOT/pseudo_dataset" \
  --max-samples-per-class "$MAX_SAMPLES_PER_CLASS" \
  --variants-per-view "$VARIANTS_PER_VIEW" \
  --seed "$SEED"

echo "[3/4] Oracle sanity baseline"
python code/proxy_oracle_diff_baseline.py \
  --manifest "$OUT_ROOT/pseudo_dataset/manifest.csv" \
  --dataset-root "$OUT_ROOT/pseudo_dataset" \
  --output-root "$OUT_ROOT/oracle_diff_baseline" \
  --zip-path "$OUT_ROOT/oracle_diff_baseline.zip"

echo "[4/4] Evaluate available A-board candidates"
python code/aboard_proxy_validation.py \
  --manifest "$OUT_ROOT/pseudo_dataset/manifest.csv" \
  --dataset-root "$OUT_ROOT/pseudo_dataset" \
  --use-default-candidates \
  --output-csv "$OUT_ROOT/aboard_proxy_metrics.csv" \
  --max-pixels-per-image "$MAX_PIXELS_PER_IMAGE" \
  --seed "$SEED"

echo "Wrote $OUT_ROOT/aboard_proxy_metrics.csv"
echo "Sort key: proxy_score. Highest row is the package to submit first."
