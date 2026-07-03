#!/usr/bin/env bash
# INP-Former 768px A-board candidate runner
# Key differences from previous 512-cache run:
#   1. input_size=768 crop_size=700 (high-res, catches fine scratches)
#   2. Train/test on ORIGINAL data (not 512-cache), or set TRAIN_ROOT/TEST_ROOT explicitly
#   3. Global per-class mask normalization (not per-image robust_u8)
#   4. Score/mask separation: CSV from old99, masks from INP-Former
set -euo pipefail

ROOT="${ROOT:-/root/autodl-tmp/tianchi_csig_iad}"
PYTHON="${PYTHON:-python}"
# IMPORTANT: must be original full-resolution data, NOT cache_512_png
# 768px input on 512px-cached images would just upscale noise, not recover details
TRAIN_ROOT="${TRAIN_ROOT:-$ROOT/data/extracted/Train/Train}"
TEST_ROOT="${TEST_ROOT:-$ROOT/data/extracted/Test_A/Test_A}"
# Use softgate zip as score source — more reliable than scoreonly zip (BadZipFile risk)
OLD99_ZIP="${OLD99_ZIP:-$ROOT/submissions/submission_softgate_zb010_fa035.zip}"
INP_REPO="${INP_REPO:-$ROOT/work_90plus/repos/INP-Former}"
RUN_NAME="${RUN_NAME:-inpformer_hires768_aboard}"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/$RUN_NAME}"
FINAL_ZIP="${FINAL_ZIP:-$ROOT/submissions/submission_${RUN_NAME}_old99score.zip}"

# Export so Python heredocs can read these via os.environ.get()
export OUT_DIR TRAIN_ROOT TEST_ROOT OLD99_ZIP RUN_NAME ROOT

INPUT_SIZE="${INPUT_SIZE:-768}"
CROP_SIZE="${CROP_SIZE:-700}"
EPOCHS="${EPOCHS:-60}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-8}"
ENCODER="${ENCODER:-dinov2reg_vit_base_14}"

cd "$ROOT"
mkdir -p outputs submissions logs

echo "[preflight] $(date '+%F %T')"
"$PYTHON" --version
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader 2>/dev/null || echo "no GPU info"
echo "train_root=$TRAIN_ROOT"
echo "test_root=$TEST_ROOT"
find "$TRAIN_ROOT" -mindepth 2 -maxdepth 2 -type d | wc -l | awk '{print "train_sample_dirs="$1}'
find "$TEST_ROOT"  -mindepth 2 -maxdepth 2 -type d | wc -l | awk '{print "test_sample_dirs="$1}'

# ── Clone / update INP-Former repo ────────────────────────────────────────────
if [[ ! -d "$INP_REPO" ]]; then
    mkdir -p "$(dirname "$INP_REPO")"
    git clone --depth 1 https://github.com/luow23/INP-Former "$INP_REPO"
fi
cp "$ROOT/tmp/csig_inpformer_candidate.py" "$INP_REPO/csig_inpformer_candidate_hires.py"

# ── Step 1: Train + Infer at 768px ────────────────────────────────────────────
echo ""
echo "[1/4] Train+Infer INP-Former 768px  $(date '+%T')"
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
    2>&1 | tee "$ROOT/logs/${RUN_NAME}.train_infer.log"

cd "$ROOT"
echo "[1/4] done  $(date '+%T')"

# ── Step 2: Global per-class mask normalization from raw .npy ──────────────────
# The existing script saves raw .npy maps but normalizes masks per-image (robust_u8).
# This step rebuilds masks using global per-class percentiles so normal images stay
# dark and defect images stand out — fixing the key P-AP bottleneck.
echo ""
echo "[2/4] Global per-class mask normalization  $(date '+%T')"
"$PYTHON" - <<'PYEOF'
import os, numpy as np, cv2, json
from pathlib import Path

OUT_DIR = Path(os.environ.get("OUT_DIR", "outputs/inpformer_hires768_aboard"))
maps_root  = OUT_DIR / "maps"   # csig_inpformer_candidate.py saves here (line 190)
masks_root = OUT_DIR / "predicted_masks"

# --- collect per-(class,view) raw values from the .npy files ---
class_view_vals = {}   # (cls, view) -> list of flat arrays
print("Collecting raw .npy stats...", flush=True)
for cls_dir in sorted(maps_root.iterdir()):
    if not cls_dir.is_dir(): continue
    for sample_dir in sorted(cls_dir.iterdir()):
        if not sample_dir.is_dir(): continue
        for npy_path in sorted(sample_dir.glob("*.npy")):
            view = int(npy_path.stem)
            arr = np.load(npy_path).astype(np.float32)
            key = (cls_dir.name, view)
            class_view_vals.setdefault(key, []).append(arr.ravel()[::4])  # subsample

# --- compute global scale: use bottom-50% images (normal-looking) ---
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
print(f"Computed scales for {len(scales)} (class,view) pairs", flush=True)

# --- re-write masks with global scaling ---
OUTPUT_MASK_SIZE = (448, 448)
print("Writing globally-normalized masks...", flush=True)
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

print("Done re-writing masks.", flush=True)
PYEOF
echo "[2/4] done  $(date '+%T')"

# ── Step 3: Validate raw masks ────────────────────────────────────────────────
echo ""
echo "[3/4] Validate raw INP-Former zip  $(date '+%T')"
# rebuild zip with globally-normalized masks
"$PYTHON" - <<'PYEOF'
import zipfile, csv
from pathlib import Path
import os

OUT_DIR  = Path(os.environ.get("OUT_DIR", "outputs/inpformer_hires768_aboard"))
csv_path = OUT_DIR / "submission.csv"
masks_root = OUT_DIR / "predicted_masks"
zip_path   = OUT_DIR / "raw_global_norm.zip"

if zip_path.exists():
    zip_path.unlink()
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
    z.write(csv_path, "submission.csv")
    for p in sorted(masks_root.rglob("*_mask.png")):
        z.write(p, p.relative_to(OUT_DIR).as_posix())
print(f"Rebuilt zip: {zip_path}  ({zip_path.stat().st_size/1e6:.1f} MB)", flush=True)
PYEOF

"$PYTHON" code/validate_submission.py "$OUT_DIR/raw_global_norm.zip" \
    2>&1 | tee "logs/${RUN_NAME}.raw_validate.log"

# ── Step 3.5: Mask quality diagnostic (MUST PASS before submitting) ───────────
# Check if INP-Former masks discriminate normal vs anomalous groups.
# If ratio < 1.3 → masks are flat (same problem as EfficientAD x4), do NOT submit.
echo ""
echo "[3.5/4] Mask quality diagnostic  $(date '+%T')"
"$PYTHON" - <<'PYEOF'
import zipfile, csv, io, numpy as np, cv2, sys, os

zip_path   = os.path.join(os.environ["OUT_DIR"], "raw_global_norm.zip")
score_zip  = os.environ["OLD99_ZIP"]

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

sv = np.array([scores[g] for g in group_max if g in scores])
mv = np.array([group_max[g] for g in group_max if g in scores])

thr = np.percentile(sv, 50)
low_mean  = mv[sv < thr].mean()
high_mean = mv[sv >= thr].mean()
ratio = high_mean / max(low_mean, 1.0)
zero_pct  = (mv == 0).mean() * 100

print(f"Low-score  groups (normal):  mask mean={low_mean:.1f}")
print(f"High-score groups (anomaly): mask mean={high_mean:.1f}")
print(f"Discrimination ratio: {ratio:.2f}x  (need >= 1.3 to be useful)")
print(f"All-black masks: {zero_pct:.1f}%")

PASS = ratio >= 1.3 and zero_pct < 20
print()
if PASS:
    print("DIAGNOSTIC: PASS — masks show discrimination, OK to fuse and submit.")
else:
    print("DIAGNOSTIC: FAIL — masks are flat (ratio<1.3) or too many black masks.")
    print("  Do NOT waste a submission on this package.")
    print("  Investigate: check OUT_DIR/maps/ for non-zero .npy files.")
    sys.exit(1)
PYEOF

echo "[3.5/4] done  $(date '+%T')"

# ── Step 4: Score/mask separation — old99 CSV + INP-Former masks ──────────────
echo ""
echo "[4/4] Score/mask separation fusion  $(date '+%T')"
"$PYTHON" code/score_mask_fusion.py \
    --score-source "$OLD99_ZIP" \
    --mask-source  "$OUT_DIR" \
    --output-dir   "$OUT_DIR/old99_fused" \
    --zip-path     "$FINAL_ZIP"

"$PYTHON" code/validate_submission.py "$FINAL_ZIP" \
    2>&1 | tee "logs/${RUN_NAME}.final_validate.log"

ls -lh "$FINAL_ZIP"
echo ""
echo "=============================="
echo "Final candidate: $FINAL_ZIP"
echo "Submit this: old99 image scores + INP-Former 768px global-norm masks"
echo "=============================="
