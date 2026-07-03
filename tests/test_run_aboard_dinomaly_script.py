from pathlib import Path


def test_dinomaly_runner_uses_safe_inference_defaults() -> None:
    script = Path("scripts/run_aboard_dinomaly_candidate.sh").read_text(encoding="utf-8")

    assert 'INFER_NUM_WORKERS="${INFER_NUM_WORKERS:-0}"' in script
    assert 'INFER_PREFETCH_FACTOR="${INFER_PREFETCH_FACTOR:-2}"' in script
    assert 'INFER_NO_AMP="${INFER_NO_AMP:-1}"' in script
    assert "--num_workers \"$INFER_NUM_WORKERS\"" in script
    assert "--prefetch_factor \"$INFER_PREFETCH_FACTOR\"" in script
    assert '"${INFER_AMP_FLAG[@]}"' in script
