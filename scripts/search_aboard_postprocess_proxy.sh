#!/usr/bin/env bash
set -euo pipefail

BASE="${BASE:-/root/autodl-tmp/tianchi_csig_iad}"
if [[ ! -d "$BASE" ]]; then
  BASE="$(pwd)"
fi
cd "$BASE"

SOURCE="${SOURCE:-outputs/dinomaly2_vitb_a_full50k}"
SCORE_SOURCE="${SCORE_SOURCE:-submissions/submission_scoreonly_old99_dinov2_1.zip}"
PREFIX="${PREFIX:-dinomaly2}"
OUT_ROOT="${OUT_ROOT:-outputs/proxy_aboard_seen/postprocess_search}"
PROXY_ROOT="${PROXY_ROOT:-outputs/proxy_aboard_seen}"
MAX_PIXELS_PER_IMAGE="${MAX_PIXELS_PER_IMAGE:-20000}"
SEED="${SEED:-20260630}"

mkdir -p "$OUT_ROOT"

declare -a CANDIDATES=()
declare -a NAMES=()

make_candidate() {
  local name="$1"
  local view_gate="$2"
  local min_area="$3"
  local gamma="$4"
  local work="$OUT_ROOT/$name"
  local fused="$work/raw_score_mask"
  local post="$work/post"
  local zip="$work/${name}.zip"

  python code/score_mask_fusion.py \
    --score-source "$SCORE_SOURCE" \
    --mask-source "$SOURCE" \
    --output-dir "$fused" \
    --zip-path "$work/raw.zip"

  python code/postprocess_submission_masks.py \
    --source "$fused" \
    --output-dir "$post" \
    --zip-path "$zip" \
    --score-gate 0.02 \
    --view-gate-ratio "$view_gate" \
    --min-component-area "$min_area" \
    --open-kernel 0 \
    --close-kernel 3 \
    --blur-sigma 0.4 \
    --gamma "$gamma"

  CANDIDATES+=("$zip")
  NAMES+=("$name")
}

make_candidate "${PREFIX}_vg025_a8_g075" 0.25 8 0.75
make_candidate "${PREFIX}_vg035_a12_g085" 0.35 12 0.85
make_candidate "${PREFIX}_vg050_a24_g100" 0.50 24 1.00

python code/aboard_proxy_validation.py \
  --manifest "$PROXY_ROOT/pseudo_dataset/manifest.csv" \
  --dataset-root "$PROXY_ROOT/pseudo_dataset" \
  --candidates "${CANDIDATES[@]}" \
  --names "${NAMES[@]}" \
  --output-csv "$OUT_ROOT/postprocess_proxy_metrics.csv" \
  --max-pixels-per-image "$MAX_PIXELS_PER_IMAGE" \
  --seed "$SEED"

echo "Wrote $OUT_ROOT/postprocess_proxy_metrics.csv"
