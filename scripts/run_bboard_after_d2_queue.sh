#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/root/autodl-tmp/tianchi_csig_iad}"
OUT_ROOT="${OUT_ROOT:-$ROOT/outputs/proxy_zero_shot}"
PYTHON="${PYTHON:-python}"
WAIT_SECONDS="${WAIT_SECONDS:-120}"
D2_RUN_NAME="${D2_RUN_NAME:-dinomaly2_proxy_vitb_full50k}"
INP_SMOKE_RUN_NAME="${INP_SMOKE_RUN_NAME:-inpformer_proxy_vitb_smoke}"
INP_FULL_RUN_NAME="${INP_FULL_RUN_NAME:-inpformer_proxy_vitb_e60}"
INP_BATCH_SIZE="${INP_BATCH_SIZE:-16}"
INP_NUM_WORKERS="${INP_NUM_WORKERS:-12}"
INP_SMOKE_EPOCHS="${INP_SMOKE_EPOCHS:-5}"
INP_FULL_EPOCHS="${INP_FULL_EPOCHS:-60}"
INP_AMP="${INP_AMP:-0}"

cd "$ROOT"
mkdir -p "$OUT_ROOT/logs"

D2_METRICS="$OUT_ROOT/proxy_metrics_${D2_RUN_NAME}.csv"
echo "[queue] waiting for Dinomaly2 metrics: $D2_METRICS"
while [[ ! -s "$D2_METRICS" ]]; do
  if ! pgrep -af "csig_dinomaly2_candidate.py.*${D2_RUN_NAME}" >/dev/null; then
    echo "[queue] Dinomaly2 process is gone but metrics file is missing or empty." >&2
    exit 2
  fi
  date '+[queue] %F %T still waiting'
  sleep "$WAIT_SECONDS"
done

echo "[queue] Dinomaly2 metrics ready"
cat "$D2_METRICS"

run_inp() {
  local run_name="$1"
  local epochs="$2"
  echo "[queue] starting INP-Former run=$run_name epochs=$epochs"
  RUN_NAME="$run_name" \
    EPOCHS="$epochs" \
    BATCH_SIZE="$INP_BATCH_SIZE" \
    NUM_WORKERS="$INP_NUM_WORKERS" \
    AMP="$INP_AMP" \
    SKIP_PROXY_BUILD=1 \
    bash scripts/run_bboard_inpformer_proxy_candidate.sh \
    2>&1 | tee "$OUT_ROOT/logs/${run_name}.queue.log"
}

run_inp "$INP_SMOKE_RUN_NAME" "$INP_SMOKE_EPOCHS"

SMOKE_METRICS="$OUT_ROOT/proxy_metrics_${INP_SMOKE_RUN_NAME}.csv"
"$PYTHON" - "$SMOKE_METRICS" <<'PY'
import csv
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.exists():
    raise SystemExit(f"missing smoke metrics: {path}")
with path.open("r", encoding="utf-8-sig", newline="") as f:
    row = next(csv.DictReader(f))
missing = int(float(row.get("missing_predictions", "999999")))
print(f"[queue] INP smoke missing_predictions={missing}")
raise SystemExit(0 if missing == 0 else 3)
PY

run_inp "$INP_FULL_RUN_NAME" "$INP_FULL_EPOCHS"

echo "[queue] all queued runs finished"
cat "$OUT_ROOT/proxy_metrics_${INP_FULL_RUN_NAME}.csv"
