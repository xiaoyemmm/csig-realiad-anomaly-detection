from __future__ import annotations

import argparse
import os
import platform
import statistics
import time
from pathlib import Path
from typing import Iterable


def _parse_version(version: str | None) -> tuple[int, ...]:
    if not version:
        return ()
    parts: list[int] = []
    for token in version.replace("+", ".").split("."):
        if not token.isdigit():
            break
        parts.append(int(token))
    return tuple(parts)


def _is_blackwell_5090(device_name: str | None, capability: tuple[int, int] | None) -> bool:
    name = (device_name or "").lower()
    return "5090" in name or capability == (12, 0)


def compatibility_warnings(
    *,
    device_name: str | None,
    capability: tuple[int, int] | None,
    torch_cuda: str | None,
    cuda_available: bool,
) -> list[str]:
    warnings: list[str] = []
    if not cuda_available:
        return ["torch.cuda.is_available() is false; training will not use the GPU."]
    if _is_blackwell_5090(device_name, capability) and _parse_version(torch_cuda) < (12, 8):
        warnings.append(
            "RTX 5090/Blackwell sm_120 detected, but this PyTorch build is not CUDA 12.8+. "
            "Install a CUDA 12.8+ PyTorch wheel before training."
        )
    return warnings


def _iter_images(root: Path, limit: int) -> Iterable[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    count = 0
    for path in root.rglob("*"):
        if path.suffix.lower() in exts:
            yield path
            count += 1
            if count >= limit:
                return


def _benchmark_image_decode(root: Path | None, limit: int) -> None:
    if root is None or not root.exists():
        print("[decode] skipped: image root missing")
        return
    paths = list(_iter_images(root, limit))
    if not paths:
        print(f"[decode] skipped: no images under {root}")
        return
    try:
        import cv2
    except Exception as exc:  # pragma: no cover - depends on cloud env
        print(f"[decode] skipped: cv2 import failed: {exc}")
        return

    t0 = time.perf_counter()
    pixels = 0
    shapes: list[tuple[int, int]] = []
    for path in paths:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        pixels += int(img.shape[0] * img.shape[1])
        shapes.append((int(img.shape[0]), int(img.shape[1])))
    elapsed = max(time.perf_counter() - t0, 1e-9)
    megapixels = pixels / 1_000_000
    median_shape = statistics.median_low(shapes) if shapes else None
    print(
        "[decode] "
        f"images={len(shapes)}/{len(paths)} "
        f"elapsed={elapsed:.3f}s "
        f"throughput={len(shapes) / elapsed:.1f} img/s "
        f"mpix/s={megapixels / elapsed:.1f} "
        f"median_hw={median_shape}"
    )


def _benchmark_torch(matmul_size: int, steps: int, batch: int) -> None:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - depends on cloud env
        print(f"[torch] import failed: {exc}")
        return

    print(f"[torch] version={torch.__version__} cuda_build={torch.version.cuda}")
    print(f"[torch] cuda_available={torch.cuda.is_available()}")
    print(f"[torch] cudnn={torch.backends.cudnn.version()}")
    print(f"[torch] allow_tf32.matmul={torch.backends.cuda.matmul.allow_tf32}")
    print(f"[torch] allow_tf32.cudnn={torch.backends.cudnn.allow_tf32}")

    if not torch.cuda.is_available():
        for warning in compatibility_warnings(
            device_name=None,
            capability=None,
            torch_cuda=torch.version.cuda,
            cuda_available=False,
        ):
            print(f"[warn] {warning}")
        return

    device_name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    print(f"[cuda] device={device_name}")
    print(f"[cuda] capability=sm_{capability[0]}{capability[1]}")
    print(f"[cuda] total_memory_gb={torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f}")

    for warning in compatibility_warnings(
        device_name=device_name,
        capability=capability,
        torch_cuda=torch.version.cuda,
        cuda_available=True,
    ):
        print(f"[warn] {warning}")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda", 0)
    dtype = torch.float16
    a = torch.randn((batch, matmul_size, matmul_size), device=device, dtype=dtype)
    b = torch.randn((batch, matmul_size, matmul_size), device=device, dtype=dtype)
    torch.cuda.synchronize()
    for _ in range(5):
        _ = torch.bmm(a, b)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(steps):
        c = torch.bmm(a, b)
    torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-9)
    flops = 2.0 * batch * steps * matmul_size**3
    print(
        "[matmul] "
        f"batch={batch} size={matmul_size} steps={steps} "
        f"elapsed={elapsed:.3f}s "
        f"tflops_est={flops / elapsed / 1e12:.2f}"
    )
    print(
        "[memory] "
        f"allocated_gb={torch.cuda.memory_allocated() / 1024**3:.2f} "
        f"reserved_gb={torch.cuda.memory_reserved() / 1024**3:.2f}"
    )
    del c, a, b
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Cloud GPU preflight for CSIG Tianchi runs.")
    parser.add_argument("--image-root", type=Path, default=None, help="Optional Train/Test image root for decode throughput.")
    parser.add_argument("--decode-limit", type=int, default=256)
    parser.add_argument("--matmul-size", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch", type=int, default=2)
    args = parser.parse_args()

    print("[system] python=" + platform.python_version())
    print("[system] platform=" + platform.platform())
    print("[system] OMP_NUM_THREADS=" + str(os.environ.get("OMP_NUM_THREADS")))
    print("[system] MKL_NUM_THREADS=" + str(os.environ.get("MKL_NUM_THREADS")))
    print("[system] PYTORCH_CUDA_ALLOC_CONF=" + str(os.environ.get("PYTORCH_CUDA_ALLOC_CONF")))
    _benchmark_torch(matmul_size=args.matmul_size, steps=args.steps, batch=args.batch)
    _benchmark_image_decode(args.image_root, args.decode_limit)


if __name__ == "__main__":
    main()
