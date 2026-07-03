from __future__ import annotations

import zipfile
from pathlib import Path


def _names(path: Path) -> list[str]:
    assert path.exists(), f"run the corresponding prepare_*_cloud_bundle.ps1 first: {path}"
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
    assert all("\\" not in name for name in names)
    return names


def test_cloud_bundle_zip_entries_use_posix_paths() -> None:
    names = _names(Path("tmp/csig_90plus_cloud_bundle.zip"))

    assert "code/gpu_preflight_5090.py" in names
    assert "scripts/run_90plus_cloud.sh" in names
    assert "code/score_mask_fusion.py" in names
    assert "code/postprocess_submission_masks.py" in names
    assert "code/aboard_proxy_validation.py" in names
    assert "code/calibrate_submission_masks.py" in names
    assert "code/consensus_mask_gating.py" in names
    assert "code/dinomaly/csig_norm_utils.py" in names
    assert "code/dinomaly/csig_pseudo_seg.py" in names
    assert "code/dinomaly2/csig_dinomaly2_candidate.py" in names
    assert "scripts/run_aboard_dinomaly_candidate.sh" in names
    assert "scripts/run_aboard_dinomaly2_candidate.sh" in names
    assert "scripts/build_aboard_score_mask_fusion.sh" in names
    assert "scripts/run_aboard_proxy_validation.sh" in names
    assert "scripts/search_aboard_postprocess_proxy.sh" in names


def test_bboard_cloud_bundle_contains_proxy_training_entrypoints() -> None:
    names = _names(Path("tmp/csig_bboard_cloud_bundle.zip"))

    required = {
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
        "scripts/run_bboard_proxy_validation.sh",
        "scripts/run_bboard_dinomaly_proxy_candidate.sh",
        "scripts/run_bboard_dinomaly2_proxy_candidate.sh",
        "scripts/run_bboard_inpformer_proxy_candidate.sh",
        "scripts/run_bboard_after_d2_queue.sh",
        "scripts/run_dinomaly_proxy_candidate.sh",
        "docs/CSIG_IAD_BBOARD_CLOUD_HANDOFF.md",
        "tmp/csig_inpformer_candidate.py",
    }
    assert required.issubset(set(names))
