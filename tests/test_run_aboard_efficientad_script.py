from pathlib import Path


def test_efficientad_runner_defaults_to_smoke_and_old99_score() -> None:
    script = Path("scripts/run_aboard_efficientad_candidate.sh").read_text(encoding="utf-8")

    assert 'SMOKE_CLASSES="${SMOKE_CLASSES:-1}"' in script
    assert 'MAX_STEPS="${MAX_STEPS:-50}"' in script
    assert 'SCORE_SOURCE="${SCORE_SOURCE:-$ROOT/submissions/submission_scoreonly_old99_dinov2_1.zip}"' in script
    assert 'MASK_GAMMA="${MASK_GAMMA:-1.0}"' in script
    assert 'GLOBAL_HI_MULTIPLIER="${GLOBAL_HI_MULTIPLIER:-8.0}"' in script
    assert 'NORMAL_SCORE_THRESHOLD="${NORMAL_SCORE_THRESHOLD:--1000000000.0}"' in script
    assert '--global-hi-multiplier "$GLOBAL_HI_MULTIPLIER"' in script
    assert "code/efficientad_csig_candidate.py" in script
    assert "code/validate_submission.py" in script
    assert "submission_${RUN_NAME}.zip" in script
