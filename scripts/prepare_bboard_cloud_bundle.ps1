param(
    [string]$BundlePath = "tmp/csig_bboard_cloud_bundle.zip"
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
$BundleFullPath = Join-Path $Root $BundlePath
$BundleDir = Split-Path -Parent $BundleFullPath
New-Item -ItemType Directory -Force -Path $BundleDir | Out-Null

$Stage = Join-Path $Root "tmp/csig_bboard_cloud_bundle"
if (Test-Path $Stage) {
    Remove-Item -LiteralPath $Stage -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $Stage | Out-Null

$paths = @(
    "code/proxy_holdout_split.py",
    "code/pseudo_defect_dataset.py",
    "code/proxy_csig_layout.py",
    "code/proxy_oracle_diff_baseline.py",
    "code/evaluate_proxy_masks.py",
    "code/csig_submission_adapters.py",
    "code/csig_resize_cache.py",
    "code/gpu_preflight_5090.py",
    "code/validate_submission.py",
    "code/dinomaly/csig_dataset.py",
    "code/dinomaly/csig_norm_utils.py",
    "code/dinomaly/csig_pseudo_seg.py",
    "code/dinomaly/csig_train_uni.py",
    "code/dinomaly/csig_infer_submission.py",
    "scripts/run_bboard_proxy_validation.sh",
    "scripts/run_bboard_dinomaly_proxy_candidate.sh",
    "scripts/run_bboard_dinomaly2_proxy_candidate.sh",
    "scripts/run_bboard_inpformer_proxy_candidate.sh",
    "scripts/run_bboard_after_d2_queue.sh",
    "scripts/run_dinomaly_proxy_candidate.sh",
    "scripts/run_90plus_cloud.sh",
    "docs/CSIG_IAD_BBOARD_ZEROSHOT_DESIGN.md",
    "docs/CSIG_IAD_BBOARD_CLOUD_HANDOFF.md",
    "tmp/csig_inpformer_candidate.py",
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
