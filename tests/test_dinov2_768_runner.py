from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_aboard_dinov2_768_candidate.sh"


def test_dinov2_768_runner_uses_native_grid_and_best_softgate() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert '--model-size "${MODEL_SIZE:-768}"' in text
    assert '--patch-grid "${PATCH_GRID:-auto}"' in text
    assert 'SCORE_SOURCE="${SCORE_SOURCE:-$ROOT/submissions/submission_softgate_zb010_fa035.zip}"' in text
    assert "--zero-below 0.10" in text
    assert "--full-above 0.35" in text
    assert "--gamma 1.0" in text
