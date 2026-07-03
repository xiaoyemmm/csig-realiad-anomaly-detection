param(
    [string]$BundlePath = "tmp/csig_90plus_cloud_bundle.zip"
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
$BundleFullPath = Join-Path $Root $BundlePath
$BundleDir = Split-Path -Parent $BundleFullPath
New-Item -ItemType Directory -Force -Path $BundleDir | Out-Null

$Stage = Join-Path $Root "tmp/csig_90plus_cloud_bundle"
if (Test-Path $Stage) {
    Remove-Item -LiteralPath $Stage -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $Stage | Out-Null

$paths = @(
    "code/csig_submission_adapters.py",
    "code/dinov2_patchcore.py",
    "code/ensemble_submissions.py",
    "code/score_mask_fusion.py",
    "code/postprocess_submission_masks.py",
    "code/aboard_proxy_validation.py",
    "code/calibrate_submission_masks.py",
    "code/consensus_mask_gating.py",
    "code/calibrate_submission.py",
    "code/gpu_preflight_5090.py",
    "code/csig_resize_cache.py",
    "code/validate_submission.py",
    "code/proxy_holdout_split.py",
    "code/pseudo_defect_dataset.py",
    "code/proxy_csig_layout.py",
    "code/proxy_oracle_diff_baseline.py",
    "code/evaluate_proxy_masks.py",
    "code/dinomaly/csig_dataset.py",
    "code/dinomaly/csig_norm_utils.py",
    "code/dinomaly/csig_pseudo_seg.py",
    "code/dinomaly/csig_train_uni.py",
    "code/dinomaly/csig_infer_submission.py",
    "code/dinomaly2/csig_dinomaly2_candidate.py",
    "scripts/run_90plus_cloud.sh",
    "scripts/run_aboard_dinov2_5090_candidate.sh",
    "scripts/run_aboard_dinomaly_candidate.sh",
    "scripts/run_aboard_dinomaly2_candidate.sh",
    "scripts/build_aboard_score_mask_fusion.sh",
    "scripts/run_aboard_proxy_validation.sh",
    "scripts/search_aboard_postprocess_proxy.sh",
    "scripts/run_bboard_proxy_validation.sh",
    "scripts/run_bboard_dinomaly_proxy_candidate.sh",
    "scripts/run_bboard_dinomaly2_proxy_candidate.sh",
    "scripts/run_dinomaly_proxy_candidate.sh",
    "docs/90plus_cloud_runbook.md",
    "docs/CSIG_IAD_A榜90_可行性与设计_20260630.md",
    "docs/CSIG_IAD_A榜90_REDESIGN_HANDOFF_20260630.md",
    "docs/CSIG_IAD_BBOARD_ZEROSHOT_DESIGN.md",
    "docs/CSIG_IAD_BBOARD_CLOUD_HANDOFF.md",
    "requirements.txt"
)

foreach ($rel in $paths) {
    $src = Join-Path $Root $rel
    if (-not (Test-Path $src)) {
        throw "Missing bundle source: $rel"
    }
    $dst = Join-Path $Stage $rel
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
    Copy-Item -LiteralPath $src -Destination $dst
}

if (Test-Path $BundleFullPath) {
    Remove-Item -LiteralPath $BundleFullPath -Force
}
$ZipScriptPath = Join-Path $Stage "__make_zip.py"
@"
import zipfile
from pathlib import Path
import sys

stage = Path(sys.argv[1])
bundle = Path(sys.argv[2])
with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for path in sorted(p for p in stage.rglob("*") if p.is_file()):
        if path.name == "__make_zip.py":
            continue
        zf.write(path, path.relative_to(stage).as_posix())
"@ | Set-Content -LiteralPath $ZipScriptPath -Encoding UTF8
python $ZipScriptPath $Stage $BundleFullPath
Remove-Item -LiteralPath $ZipScriptPath -Force
Write-Host $BundleFullPath
