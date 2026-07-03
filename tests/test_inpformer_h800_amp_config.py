from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "tmp" / "csig_inpformer_candidate.py"
RUNNER = ROOT / "scripts" / "run_aboard_inpformer_h800.sh"


def test_inpformer_adapter_supports_h800_bf16_amp_and_compile() -> None:
    text = ADAPTER.read_text(encoding="utf-8")

    assert "--amp-dtype" in text
    assert "choices=('fp16', 'bf16')" in text or 'choices=("fp16", "bf16")' in text
    assert "--compile" in text
    assert "torch.amp.autocast" in text
    assert "dtype=amp_dtype(args)" in text
    assert "use_grad_scaler(args)" in text
    assert "if scaler is None:" in text
    assert "torch.compile" in text


def test_h800_runner_passes_bf16_and_compile_controls() -> None:
    text = RUNNER.read_text(encoding="utf-8")

    assert 'AMP_DTYPE="${AMP_DTYPE:-bf16}"' in text
    assert 'COMPILE="${COMPILE:-0}"' in text
    assert '--amp-dtype  "$AMP_DTYPE"' in text
    assert '"${COMPILE_FLAG[@]}"' in text
    assert 'grep -q -- "--amp-dtype"' in text
    assert 'grep -q -- "--compile"' in text
