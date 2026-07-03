#!/usr/bin/env bash
# INP-Former 768px A-board — H800 80GB optimized
# Target: generate high-quality masks + old99 score fusion → A-board submission
#
# Environment: AutoDL H800(80GB), PyTorch 2.8.0, Python 3.12, CUDA 12.8
# Expected runtime: ~1.5-2h (train) + ~20min (infer) + ~10min (post) ≈ 2h total
#
# Usage:
#   bash scripts/run_aboard_inpformer_h800.sh          # full run
#   SMOKE=1 bash scripts/run_aboard_inpformer_h800.sh  # smoke test (5 epochs, all classes)
set -euo pipefail

# ═══════════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════════
ROOT="${ROOT:-/root/autodl-tmp/tianchi_csig_iad}"
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x /root/miniconda3/bin/python ]]; then
        PYTHON="/root/miniconda3/bin/python"
    elif command -v python3 >/dev/null 2>&1; then
        PYTHON="$(command -v python3)"
    else
        PYTHON="python"
    fi
fi

TRAIN_ROOT="${TRAIN_ROOT:-$ROOT/data/extracted/Train/Train}"
TEST_ROOT="${TEST_ROOT:-$ROOT/data/extracted/Test_A/Test_A}"
OLD99_ZIP="${OLD99_ZIP:-$ROOT/submissions/submission_softgate_zb010_fa035.zip}"
INP_REPO="${INP_REPO:-$ROOT/work_90plus/repos/INP-Former}"
RUN_NAME="${RUN_NAME:-inpformer_h800_768}"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/$RUN_NAME}"
FINAL_ZIP="${FINAL_ZIP:-$ROOT/submissions/submission_${RUN_NAME}_old99score.zip}"

# H800 optimized params
ENCODER="${ENCODER:-dinov2reg_vit_base_14}"
INPUT_SIZE="${INPUT_SIZE:-768}"
CROP_SIZE="${CROP_SIZE:-700}"
EPOCHS="${EPOCHS:-60}"
BATCH_SIZE="${BATCH_SIZE:-48}"      # H800 80GB should handle this; set 32 if OOM
NUM_WORKERS="${NUM_WORKERS:-16}"    # 20 vCPU available
LR="${LR:-1e-3}"
AMP="${AMP:-1}"                     # 1=enable AMP; set AMP=0 if loss becomes NaN
AMP_DTYPE="${AMP_DTYPE:-bf16}"      # H800/Hopper preferred; use fp16 only for compatibility
COMPILE="${COMPILE:-0}"             # set COMPILE=1 after smoke; first batch has compile warmup
KEEP_OLD_OUT="${KEEP_OLD_OUT:-0}"
AUTO_RETRY_OOM="${AUTO_RETRY_OOM:-1}"

# Keep CPU-side libraries from oversubscribing the 20 vCPU box while DataLoader
# workers are already parallel. Put model caches on the data disk, not /root.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export TORCH_HOME="${TORCH_HOME:-$ROOT/.cache/torch}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ROOT/.cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_CUDNN_V8_API_ENABLED="${TORCH_CUDNN_V8_API_ENABLED:-1}"
export NVIDIA_TF32_OVERRIDE="${NVIDIA_TF32_OVERRIDE:-1}"

# Smoke test mode
if [[ "${SMOKE:-0}" == "1" ]]; then
    EPOCHS=5
    RUN_NAME="inpformer_h800_smoke"
    OUT_DIR="$ROOT/outputs/$RUN_NAME"
    FINAL_ZIP="$ROOT/submissions/submission_${RUN_NAME}.zip"
    echo ">>> SMOKE TEST MODE: 5 epochs, full classes <<<"
fi

if [[ ! -d "$TRAIN_ROOT" && -d "$ROOT/data/extracted/Train" ]]; then
    TRAIN_ROOT="$ROOT/data/extracted/Train"
fi
if [[ ! -d "$TEST_ROOT" && -d "$ROOT/data/extracted/Test_A" ]]; then
    TEST_ROOT="$ROOT/data/extracted/Test_A"
fi
if [[ -d "$TRAIN_ROOT" && -d "$ROOT/data/extracted/Train" ]]; then
    TRAIN_ROOT_PNGS=$(find "$TRAIN_ROOT" -name "*.png" 2>/dev/null | head -n 1 | wc -l)
    if [[ "$TRAIN_ROOT_PNGS" -eq 0 ]]; then
        TRAIN_ROOT="$ROOT/data/extracted/Train"
    fi
fi
if [[ -d "$TEST_ROOT" && -d "$ROOT/data/extracted/Test_A" ]]; then
    TEST_ROOT_PNGS=$(find "$TEST_ROOT" -name "*.png" 2>/dev/null | head -n 1 | wc -l)
    if [[ "$TEST_ROOT_PNGS" -eq 0 ]]; then
        TEST_ROOT="$ROOT/data/extracted/Test_A"
    fi
fi

export OUT_DIR TRAIN_ROOT TEST_ROOT OLD99_ZIP RUN_NAME ROOT

cd "$ROOT"
mkdir -p outputs submissions logs "$(dirname "$INP_REPO")" "$TORCH_HOME" "$XDG_CACHE_HOME"

# ═══════════════════════════════════════════════════════════════════════════════
# Preflight checks
# ═══════════════════════════════════════════════════════════════════════════════
echo "══════════════════════════════════════════════════════════════"
echo "[preflight] $(date '+%F %T')"
echo "══════════════════════════════════════════════════════════════"
"$PYTHON" --version
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader 2>/dev/null || echo "WARNING: no GPU"
echo "root=$ROOT"
echo "train_root=$TRAIN_ROOT"
echo "test_root=$TEST_ROOT"
echo "out_dir=$OUT_DIR"
echo "encoder=$ENCODER"
echo "batch_size=$BATCH_SIZE  input_size=$INPUT_SIZE  crop_size=$CROP_SIZE  epochs=$EPOCHS  workers=$NUM_WORKERS  amp=$AMP  amp_dtype=$AMP_DTYPE  compile=$COMPILE"
echo "torch_home=$TORCH_HOME"
df -h "$ROOT" || true

# Validate data exists
if [[ ! -d "$TRAIN_ROOT" ]]; then
    echo "FATAL: train root not found: $TRAIN_ROOT"
    echo "  If data is compressed, extract first:"
    echo "  unzip data/Train.zip -d data/extracted/"
    exit 1
fi
if [[ ! -d "$TEST_ROOT" ]]; then
    echo "FATAL: test root not found: $TEST_ROOT"
    exit 1
fi
if [[ ! -f "$OLD99_ZIP" ]]; then
    echo "FATAL: score source zip not found: $OLD99_ZIP"
    echo "  Upload submission_softgate_zb010_fa035.zip to submissions/"
    exit 1
fi

TRAIN_SAMPLES=$(find "$TRAIN_ROOT" -mindepth 2 -maxdepth 2 -type d | wc -l)
TEST_SAMPLES=$(find "$TEST_ROOT" -mindepth 2 -maxdepth 2 -type d | wc -l)
TRAIN_PNGS=$(find "$TRAIN_ROOT" -name "*.png" | wc -l)
TEST_PNGS=$(find "$TEST_ROOT" -name "*.png" | wc -l)
echo "train_samples=$TRAIN_SAMPLES  test_samples=$TEST_SAMPLES"
echo "train_pngs=$TRAIN_PNGS  test_pngs=$TEST_PNGS"

if [[ "$TRAIN_PNGS" -lt 4500 ]]; then
    echo "FATAL: too few train PNGs ($TRAIN_PNGS), check TRAIN_ROOT path"
    exit 1
fi
if [[ "$TEST_PNGS" -lt 3500 ]]; then
    echo "FATAL: too few test PNGs ($TEST_PNGS), check TEST_ROOT path"
    exit 1
fi

if [[ -d "$OUT_DIR" && "$KEEP_OLD_OUT" != "1" ]]; then
    BACKUP_DIR="${OUT_DIR}.prev.$(date '+%Y%m%d_%H%M%S')"
    echo "Existing OUT_DIR found; moving it aside to avoid stale maps:"
    echo "  $OUT_DIR -> $BACKUP_DIR"
    mv "$OUT_DIR" "$BACKUP_DIR"
fi
mkdir -p "$OUT_DIR"

# ═══════════════════════════════════════════════════════════════════════════════
# Install dependencies
# ═══════════════════════════════════════════════════════════════════════════════
echo ""
echo "[deps] checking dependencies..."
set +e
"$PYTHON" - <<'PYEOF'
import importlib.util
import sys
import torch

print(f"torch={torch.__version__} cuda={torch.cuda.is_available()}", flush=True)
if not torch.cuda.is_available():
    raise SystemExit("FATAL: torch cannot see CUDA; do not start an H800 run.")
print(f"gpu={torch.cuda.get_device_name(0)}", flush=True)
total = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f"gpu_mem_gb={total:.1f}", flush=True)
missing = [m for m in ("cv2", "tqdm", "timm") if importlib.util.find_spec(m) is None]
if missing:
    print("MISSING_DEPS=" + ",".join(missing), flush=True)
    sys.exit(12)
PYEOF
deps_status=$?
set -e
if [[ "$deps_status" == "12" ]]; then
    echo "Installing missing lightweight Python deps with the selected interpreter..."
    "$PYTHON" -m pip install -q opencv-python-headless tqdm timm
    "$PYTHON" - <<'PYEOF'
import cv2, timm, tqdm
print("dependency import check passed", flush=True)
PYEOF
elif [[ "$deps_status" != "0" ]]; then
    echo "FATAL: dependency/GPU preflight failed with status $deps_status"
    exit "$deps_status"
fi

# ═══════════════════════════════════════════════════════════════════════════════
# Clone / setup INP-Former repo
# ═══════════════════════════════════════════════════════════════════════════════
echo ""
echo "[setup] INP-Former repo"
if [[ ! -d "$INP_REPO" ]]; then
    git clone --depth 1 https://github.com/luow23/INP-Former "$INP_REPO"
    echo "  cloned INP-Former"
else
    echo "  repo exists: $INP_REPO"
fi

cp "$ROOT/tmp/csig_inpformer_candidate.py" "$INP_REPO/csig_inpformer_candidate_hires.py"
echo "  copied csig_inpformer_candidate.py → repo"

cd "$INP_REPO"
"$PYTHON" csig_inpformer_candidate_hires.py --help >/tmp/csig_inpformer_h800_help.txt
grep -q -- "--lr" /tmp/csig_inpformer_h800_help.txt
grep -q -- "--amp" /tmp/csig_inpformer_h800_help.txt
grep -q -- "--amp-dtype" /tmp/csig_inpformer_h800_help.txt
grep -q -- "--compile" /tmp/csig_inpformer_h800_help.txt
grep -q -- "--input-size" /tmp/csig_inpformer_h800_help.txt
cd "$ROOT"

GPU_MONITOR_LOG="$ROOT/logs/${RUN_NAME}.gpu_util.csv"
GPU_MONITOR_PID=""
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw --format=csv -l 30 > "$GPU_MONITOR_LOG" 2>/dev/null &
    GPU_MONITOR_PID=$!
    trap 'if [[ -n "${GPU_MONITOR_PID:-}" ]]; then kill "$GPU_MONITOR_PID" 2>/dev/null || true; fi' EXIT
    echo "GPU utilization log: $GPU_MONITOR_LOG"
fi

# ═══════════════════════════════════════════════════════════════════════════════
# Step 1: Train + Infer at 768px
# ═══════════════════════════════════════════════════════════════════════════════
echo ""
echo "══════════════════════════════════════════════════════════════"
echo "[1/4] Train+Infer INP-Former ${INPUT_SIZE}px  $(date '+%F %T')"
echo "══════════════════════════════════════════════════════════════"

build_amp_flag() {
    AMP_FLAG=()
    if [[ "$AMP" == "1" ]]; then AMP_FLAG+=(--amp); fi
    COMPILE_FLAG=()
    if [[ "$COMPILE" == "1" ]]; then COMPILE_FLAG+=(--compile); fi
}

run_train_infer() {
    build_amp_flag
    cd "$INP_REPO"
    "$PYTHON" csig_inpformer_candidate_hires.py \
        --train-root  "$TRAIN_ROOT" \
        --test-root   "$TEST_ROOT" \
        --out-dir     "$OUT_DIR" \
        --zip-path    "$OUT_DIR/raw.zip" \
        --ckpt        "$OUT_DIR/ckpt_hires.pth" \
        --encoder     "$ENCODER" \
        --input-size  "$INPUT_SIZE" \
        --crop-size   "$CROP_SIZE" \
        --epochs      "$EPOCHS" \
        --batch-size  "$BATCH_SIZE" \
        --num-workers "$NUM_WORKERS" \
        --lr          "$LR" \
        --amp-dtype  "$AMP_DTYPE" \
        "${AMP_FLAG[@]}" \
        "${COMPILE_FLAG[@]}" \
        2>&1 | tee "$ROOT/logs/${RUN_NAME}.train_infer.log"
    return "${PIPESTATUS[0]}"
}

set +e
run_train_infer
TRAIN_STATUS=$?
set -e

if [[ "$TRAIN_STATUS" != "0" ]]; then
    if [[ "$AUTO_RETRY_OOM" == "1" ]] && [[ "$BATCH_SIZE" -gt 32 ]] && grep -Eiq "out of memory|CUDA error.*memory|CUBLAS_STATUS_ALLOC_FAILED" "$ROOT/logs/${RUN_NAME}.train_infer.log"; then
        echo ""
        echo "CUDA OOM detected with BATCH_SIZE=$BATCH_SIZE. Retrying once with BATCH_SIZE=32."
        FAILED_DIR="${OUT_DIR}.failed_oom.$(date '+%Y%m%d_%H%M%S')"
        mv "$OUT_DIR" "$FAILED_DIR" 2>/dev/null || true
        mkdir -p "$OUT_DIR"
        BATCH_SIZE=32
        set +e
        run_train_infer
        TRAIN_STATUS=$?
        set -e
    fi
fi

cd "$ROOT"
if [[ "$TRAIN_STATUS" != "0" ]]; then
    echo "FATAL: INP-Former train/infer failed with status $TRAIN_STATUS"
    echo "See logs/${RUN_NAME}.train_infer.log"
    exit "$TRAIN_STATUS"
fi

echo "[1/4] done  $(date '+%F %T')"

# Verify raw outputs exist
if [[ ! -d "$OUT_DIR/maps" ]]; then
    echo "FATAL: $OUT_DIR/maps not found after training. Check train_infer.log"
    exit 1
fi
NPY_COUNT=$(find "$OUT_DIR/maps" -name "*.npy" | wc -l)
echo "  raw .npy maps: $NPY_COUNT"
if [[ "$NPY_COUNT" -lt 100 ]]; then
    echo "FATAL: too few .npy maps ($NPY_COUNT), training likely failed"
    exit 1
fi

# ═══════════════════════════════════════════════════════════════════════════════
# Step 2: Global per-class mask normalization
# ═══════════════════════════════════════════════════════════════════════════════
echo ""
echo "══════════════════════════════════════════════════════════════"
echo "[2/4] Global per-class mask normalization  $(date '+%F %T')"
echo "══════════════════════════════════════════════════════════════"
"$PYTHON" - <<'PYEOF'
import os, numpy as np, cv2, json
from pathlib import Path

OUT_DIR = Path(os.environ["OUT_DIR"])
maps_root  = OUT_DIR / "maps"
masks_root = OUT_DIR / "predicted_masks"

class_view_vals = {}
print("Collecting raw .npy stats...", flush=True)
count = 0
for cls_dir in sorted(maps_root.iterdir()):
    if not cls_dir.is_dir(): continue
    for sample_dir in sorted(cls_dir.iterdir()):
        if not sample_dir.is_dir(): continue
        for npy_path in sorted(sample_dir.glob("*.npy")):
            view = int(npy_path.stem)
            arr = np.load(npy_path).astype(np.float32)
            key = (cls_dir.name, view)
            class_view_vals.setdefault(key, []).append(arr.ravel()[::4])
            count += 1
print(f"  loaded {count} maps across {len(class_view_vals)} (class,view) groups", flush=True)

scales = {}
for key, chunks in class_view_vals.items():
    img_maxes = [float(c.max()) for c in chunks]
    thr = float(np.percentile(img_maxes, 50))
    normal_chunks = [c for c, mx in zip(chunks, img_maxes) if mx <= thr] or chunks
    vals = np.concatenate(normal_chunks)
    scales[key] = {
        "lo": float(np.percentile(vals, 1)),
        "hi": float(np.percentile(vals, 99)),
    }

with open(OUT_DIR / "global_scales.json", "w") as f:
    json.dump({f"{k[0]}__{k[1]}": v for k, v in scales.items()}, f, indent=2)
print(f"  computed scales for {len(scales)} (class,view) pairs", flush=True)

OUTPUT_MASK_SIZE = (448, 448)
print("Writing globally-normalized masks...", flush=True)
written = 0
for cls_dir in sorted(maps_root.iterdir()):
    if not cls_dir.is_dir(): continue
    for sample_dir in sorted(cls_dir.iterdir()):
        if not sample_dir.is_dir(): continue
        out_sample = masks_root / cls_dir.name / sample_dir.name
        out_sample.mkdir(parents=True, exist_ok=True)
        for npy_path in sorted(sample_dir.glob("*.npy")):
            view = int(npy_path.stem)
            key = (cls_dir.name, view)
            arr = np.load(npy_path).astype(np.float32)
            sc = scales.get(key, {"lo": 0.0, "hi": 1.0})
            lo, hi = sc["lo"], sc["hi"]
            denom = max(hi - lo, 1e-6)
            norm = np.clip((arr - lo) / denom, 0.0, 1.0)
            mask = cv2.resize(norm, OUTPUT_MASK_SIZE, interpolation=cv2.INTER_CUBIC)
            mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=0.8)
            heat = np.clip(mask * 255.0, 0, 255).astype(np.uint8)
            cv2.imwrite(str(out_sample / f"{view}_mask.png"), heat)
            written += 1
print(f"  wrote {written} globally-normalized masks", flush=True)
PYEOF
echo "[2/4] done  $(date '+%F %T')"

# ═══════════════════════════════════════════════════════════════════════════════
# Step 3: Rebuild zip with global-norm masks
# ═══════════════════════════════════════════════════════════════════════════════
echo ""
echo "[3/4] Rebuild zip + validate  $(date '+%F %T')"
"$PYTHON" - <<'PYEOF'
import zipfile, csv, os
from pathlib import Path

OUT_DIR  = Path(os.environ["OUT_DIR"])
csv_path = OUT_DIR / "submission.csv"
masks_root = OUT_DIR / "predicted_masks"
zip_path   = OUT_DIR / "raw_global_norm.zip"

if not csv_path.exists():
    raise FileNotFoundError(f"No submission.csv at {csv_path}")

if zip_path.exists():
    zip_path.unlink()
masks = sorted(masks_root.rglob("*_mask.png"))
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
    z.write(csv_path, "submission.csv")
    for p in masks:
        z.write(p, p.relative_to(OUT_DIR).as_posix())
print(f"  zip: {zip_path}  ({zip_path.stat().st_size/1e6:.1f} MB, {len(masks)} masks)", flush=True)
PYEOF

"$PYTHON" code/validate_submission.py "$OUT_DIR/raw_global_norm.zip" \
    2>&1 | tee "logs/${RUN_NAME}.raw_validate.log"
echo "[3/4] done  $(date '+%F %T')"

# ═══════════════════════════════════════════════════════════════════════════════
# Step 3.5: Mask quality diagnostic — MUST PASS
# ═══════════════════════════════════════════════════════════════════════════════
echo ""
echo "══════════════════════════════════════════════════════════════"
echo "[3.5] Mask quality diagnostic  $(date '+%F %T')"
echo "══════════════════════════════════════════════════════════════"
"$PYTHON" - <<'PYEOF'
import zipfile, csv, io, numpy as np, cv2, sys, os

zip_path  = os.path.join(os.environ["OUT_DIR"], "raw_global_norm.zip")
score_zip = os.environ["OLD99_ZIP"]

with zipfile.ZipFile(score_zip) as z:
    scores = {r["group_folder"]: float(r["anomaly_score"])
              for r in csv.DictReader(io.TextIOWrapper(z.open("submission.csv")))}

with zipfile.ZipFile(zip_path) as z:
    masks = [n for n in z.namelist() if n.endswith("_mask.png")]
    group_max = {}
    for m in masks:
        parts = m.split("/")
        if len(parts) < 4: continue
        group = f"{parts[1]}/{parts[2]}"
        arr = cv2.imdecode(np.frombuffer(z.read(m), np.uint8), cv2.IMREAD_GRAYSCALE)
        if arr is not None:
            group_max[group] = max(group_max.get(group, 0), int(arr.max()))

matched = [g for g in group_max if g in scores]
sv = np.array([scores[g] for g in matched])
mv = np.array([group_max[g] for g in matched])

thr = np.percentile(sv, 50)
low_mean  = mv[sv < thr].mean()
high_mean = mv[sv >= thr].mean()
ratio = high_mean / max(low_mean, 1.0)
zero_pct = (mv == 0).mean() * 100

# Extended diagnostics
low_p99  = np.percentile(mv[sv < thr], 99)
high_p99 = np.percentile(mv[sv >= thr], 99)
low_d128  = (mv[sv < thr] > 128).mean() * 100
high_d128 = (mv[sv >= thr] > 128).mean() * 100

print(f"  Matched groups: {len(matched)}")
print(f"  Low-score  (normal):  mean={low_mean:.1f}  p99={low_p99:.0f}  >128={low_d128:.1f}%")
print(f"  High-score (anomaly): mean={high_mean:.1f}  p99={high_p99:.0f}  >128={high_d128:.1f}%")
print(f"  Ratios: mean={ratio:.2f}x  p99={high_p99/max(low_p99,1):.2f}x  d128={high_d128/max(low_d128,0.1):.2f}x")
print(f"  All-black masks: {zero_pct:.1f}%")
print()

PASS = ratio >= 1.3 and zero_pct < 20
if PASS:
    print("DIAGNOSTIC: PASS")
    print("  Masks discriminate normal vs anomalous. Proceed to fusion.")
else:
    print("DIAGNOSTIC: FAIL")
    print(f"  ratio={ratio:.2f} (need>=1.3)  zero_pct={zero_pct:.1f}% (need<20%)")
    print("  Do NOT submit this package.")
    print("  Check: are .npy maps non-zero? Is global normalization working?")
    sys.exit(1)
PYEOF
echo "[3.5] done  $(date '+%F %T')"

# ═══════════════════════════════════════════════════════════════════════════════
# Step 4: Score/mask separation — old99 CSV + INP-Former global-norm masks
# ═══════════════════════════════════════════════════════════════════════════════
echo ""
echo "══════════════════════════════════════════════════════════════"
echo "[4/4] Score/mask fusion  $(date '+%F %T')"
echo "══════════════════════════════════════════════════════════════"
"$PYTHON" code/score_mask_fusion.py \
    --score-source "$OLD99_ZIP" \
    --mask-source  "$OUT_DIR" \
    --output-dir   "$OUT_DIR/old99_fused" \
    --zip-path     "$FINAL_ZIP"

"$PYTHON" code/validate_submission.py "$FINAL_ZIP" \
    2>&1 | tee "logs/${RUN_NAME}.final_validate.log"

echo ""
echo "══════════════════════════════════════════════════════════════"
echo "DONE  $(date '+%F %T')"
echo "══════════════════════════════════════════════════════════════"
ls -lh "$FINAL_ZIP"
echo ""
echo "Final candidate: $FINAL_ZIP"
echo "  Image scores: from $OLD99_ZIP"
echo "  Pixel masks:  INP-Former ${INPUT_SIZE}px, global per-class normalization"
echo ""
echo "Next: download and submit on competition platform"
echo "  scp root@<host>:$FINAL_ZIP ."
echo "══════════════════════════════════════════════════════════════"
