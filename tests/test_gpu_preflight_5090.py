from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import gpu_preflight_5090 as preflight


def test_blackwell_cuda_128_requirement_warns_for_old_torch_build() -> None:
    warnings = preflight.compatibility_warnings(
        device_name="NVIDIA GeForce RTX 5090",
        capability=(12, 0),
        torch_cuda="12.4",
        cuda_available=True,
    )

    assert any("CUDA 12.8+" in warning for warning in warnings)
    assert any("sm_120" in warning for warning in warnings)


def test_blackwell_cuda_128_requirement_passes_for_current_torch_build() -> None:
    warnings = preflight.compatibility_warnings(
        device_name="NVIDIA GeForce RTX 5090",
        capability=(12, 0),
        torch_cuda="12.8",
        cuda_available=True,
    )

    assert warnings == []


def test_non_blackwell_old_cuda_does_not_trigger_5090_specific_warning() -> None:
    warnings = preflight.compatibility_warnings(
        device_name="NVIDIA GeForce RTX 4090",
        capability=(8, 9),
        torch_cuda="12.1",
        cuda_available=True,
    )

    assert warnings == []


def test_missing_cuda_is_reported() -> None:
    warnings = preflight.compatibility_warnings(
        device_name=None,
        capability=None,
        torch_cuda=None,
        cuda_available=False,
    )

    assert warnings == ["torch.cuda.is_available() is false; training will not use the GPU."]
