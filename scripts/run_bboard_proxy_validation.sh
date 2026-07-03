#!/usr/bin/env bash
set -euo pipefail

BASE="${BASE:-/root/autodl-tmp/tianchi_csig_iad}"
if [[ ! -d "$BASE" ]]; then
  BASE="$(pwd)"
fi

cd "$BASE"

TRAIN_ROOT="${TRAIN_ROOT:-$BASE/data/extracted/Train/Train}"
OUT_ROOT="${OUT_ROOT:-$BASE/outputs/proxy_zero_shot}"
HOLDOUT_COUNT="${HOLDOUT_COUNT:-10}"
MAX_SAMPLES_PER_CLASS="${MAX_SAMPLES_PER_CLASS:-20}"
VARIANTS_PER_VIEW="${VARIANTS_PER_VIEW:-1}"
SEED="${SEED:-20260630}"
MAX_PIXELS_PER_IMAGE="${MAX_PIXELS_PER_IMAGE:-20000}"
PROXY_CANDIDATES_DIR="${PROXY_CANDIDATES_DIR:-$OUT_ROOT/candidates}"

mkdir -p "$OUT_ROOT"

python code/proxy_holdout_split.py \
  --train-root "$TRAIN_ROOT" \
  --holdout-count "$HOLDOUT_COUNT" \
  --seed "$SEED" \
  --output-json "$OUT_ROOT/holdout_split.json" \
  --output-csv "$OUT_ROOT/holdout_split.csv"

python code/pseudo_defect_dataset.py \
  --train-root "$TRAIN_ROOT" \
  --split-json "$OUT_ROOT/holdout_split.json" \
  --output-root "$OUT_ROOT/pseudo_dataset" \
  --max-samples-per-class "$MAX_SAMPLES_PER_CLASS" \
  --variants-per-view "$VARIANTS_PER_VIEW" \
  --seed "$SEED"

python code/proxy_csig_layout.py export-seen-train \
  --train-root "$TRAIN_ROOT" \
  --split-json "$OUT_ROOT/holdout_split.json" \
  --output-root "$OUT_ROOT/seen_train_csig"

python code/proxy_csig_layout.py export-proxy-test \
  --dataset-root "$OUT_ROOT/pseudo_dataset" \
  --manifest "$OUT_ROOT/pseudo_dataset/manifest.csv" \
  --output-root "$OUT_ROOT/proxy_test_csig" \
  --mapping-csv "$OUT_ROOT/proxy_test_mapping.csv"

python code/proxy_oracle_diff_baseline.py \
  --manifest "$OUT_ROOT/pseudo_dataset/manifest.csv" \
  --dataset-root "$OUT_ROOT/pseudo_dataset" \
  --output-root "$OUT_ROOT/oracle_diff_baseline" \
  --zip-path "$OUT_ROOT/oracle_diff_baseline.zip"

declare -a CANDIDATES=()
declare -a NAMES=()

add_candidate() {
  local name="$1"
  local path="$2"
  if [[ -e "$path" ]]; then
    CANDIDATES+=("$path")
    NAMES+=("$name")
  fi
}

add_candidate oracle_diff "$OUT_ROOT/oracle_diff_baseline"

if [[ -d "$PROXY_CANDIDATES_DIR" ]]; then
  while IFS= read -r -d '' candidate_dir; do
    name="$(basename "$candidate_dir")"
    add_candidate "$name" "$candidate_dir"
  done < <(find "$PROXY_CANDIDATES_DIR" -mindepth 1 -maxdepth 1 -type d -print0 | sort -z)
fi

if [[ "${#CANDIDATES[@]}" -eq 0 ]]; then
  echo "No proxy candidates found; generated proxy dataset only."
  exit 0
fi

python code/evaluate_proxy_masks.py \
  --manifest "$OUT_ROOT/pseudo_dataset/manifest.csv" \
  --dataset-root "$OUT_ROOT/pseudo_dataset" \
  --candidates "${CANDIDATES[@]}" \
  --names "${NAMES[@]}" \
  --output-csv "$OUT_ROOT/proxy_metrics.csv" \
  --max-pixels-per-image "$MAX_PIXELS_PER_IMAGE" \
  --seed "$SEED"

echo "Wrote $OUT_ROOT/proxy_metrics.csv"
echo "Put model proxy predictions under $PROXY_CANDIDATES_DIR/<candidate>/predicted_masks/<prediction_mask> to compare real candidates."
echo "CSIG-style proxy train root: $OUT_ROOT/seen_train_csig"
echo "CSIG-style proxy test root:  $OUT_ROOT/proxy_test_csig"
echo "After model inference, remap with:"
echo "python code/proxy_csig_layout.py remap-predictions --mapping-csv $OUT_ROOT/proxy_test_mapping.csv --source-root <model_output_dir> --output-root $PROXY_CANDIDATES_DIR/<candidate_name>"
