$ErrorActionPreference = "Stop"

$Root = Resolve-Path "$PSScriptRoot\.."
Set-Location $Root

$Out = "outputs\proxy_dinov2_real_smoke"
$TrainRoot = "data\extracted\Train\Train"

& python code\proxy_holdout_split.py @(
  "--protocol", "aboard_seen",
  "--train-root", $TrainRoot,
  "--seed", "20260630",
  "--output-json", "$Out\seen_split.json",
  "--output-csv", "$Out\seen_split.csv"
)

& python code\pseudo_defect_dataset.py @(
  "--train-root", $TrainRoot,
  "--split-json", "$Out\seen_split.json",
  "--output-root", "$Out\pseudo_dataset",
  "--max-samples-per-class", "1",
  "--variants-per-view", "1",
  "--seed", "20260630"
)

& python code\proxy_dinov2_runner.py @(
  "--manifest", "$Out\pseudo_dataset\manifest.csv",
  "--dataset-root", "$Out\pseudo_dataset",
  "--train-root", $TrainRoot,
  "--proxy-test-root", "$Out\proxy_test_root",
  "--dinov2-output", "$Out\dinov2_proxy_pred",
  "--adapted-output", "$Out\dinov2_proxy_adapted",
  "--metrics-csv", "$Out\dinov2_proxy_metrics.csv",
  "--model", "dinov2_vits14",
  "--device", "auto",
  "--threads", "8",
  "--limit-classes", "2",
  "--limit-train-samples", "2",
  "--limit-test-samples", "2",
  "--max-patches-per-view", "512",
  "--model-size", "224",
  "--patch-grid", "16",
  "--memory-selection", "rp_coreset",
  "--heatmap-normalization", "global",
  "--global-heatmap-scale", "1.15",
  "--global-heatmap-baseline", "0.30",
  "--max-pixels-per-image", "2000"
)

Get-Content "$Out\dinov2_proxy_metrics.csv"
