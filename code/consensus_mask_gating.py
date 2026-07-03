from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

IMAGE_SIZE = (448, 448)


def extract_if_zip(path: Path, work_dir: Path, name: str) -> Path:
    if path.suffix.lower() != ".zip":
        return path
    out = work_dir / name
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as zf:
        zf.extractall(out)
    return out


def read01(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    if img.shape != IMAGE_SIZE:
        img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0


def make_zip(output_dir: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        zf.write(output_dir / "submission.csv", "submission.csv")
        for mask_path in sorted((output_dir / "predicted_masks").rglob("*_mask.png")):
            zf.write(mask_path, mask_path.relative_to(output_dir).as_posix())


def consensus_gate_submission(
    base_root: Path,
    gate_roots: list[Path],
    output_dir: Path,
    zip_path: Path,
    base_threshold: float,
    gate_threshold: float,
    dilate_kernel: int,
) -> Path:
    masks_root = base_root / "predicted_masks"
    if not masks_root.exists():
        raise FileNotFoundError(masks_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_masks = output_dir / "predicted_masks"
    if out_masks.exists():
        shutil.rmtree(out_masks)
    out_masks.mkdir(parents=True, exist_ok=True)
    shutil.copy2(base_root / "submission.csv", output_dir / "submission.csv")

    for base_mask in sorted(masks_root.rglob("*_mask.png")):
        rel = base_mask.relative_to(masks_root)
        base = read01(base_mask)
        keep = base >= base_threshold
        for gate_root in gate_roots:
            gate_path = gate_root / "predicted_masks" / rel
            if gate_path.exists():
                keep &= read01(gate_path) >= gate_threshold
            else:
                keep &= False
        if dilate_kernel > 1:
            kernel = np.ones((dilate_kernel, dilate_kernel), dtype=np.uint8)
            keep = cv2.dilate(keep.astype(np.uint8), kernel, iterations=1).astype(bool)
        out = np.where(keep, base, 0.0)
        out_path = out_masks / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), np.clip(out * 255.0, 0, 255).astype(np.uint8))

    make_zip(output_dir, zip_path)
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Keep only high-confidence mask regions agreed on by multiple submissions.")
    parser.add_argument("--base", type=Path, required=True, help="output dir or zip whose mask intensities are kept")
    parser.add_argument("--gates", nargs="+", type=Path, required=True, help="output dirs/zips used as high-confidence gates")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--zip-path", type=Path, required=True)
    parser.add_argument("--base-threshold", type=float, default=0.5)
    parser.add_argument("--gate-threshold", type=float, default=0.5)
    parser.add_argument("--dilate-kernel", type=int, default=3)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        base_root = extract_if_zip(args.base, work, "base")
        gate_roots = [extract_if_zip(path, work, f"gate_{idx}") for idx, path in enumerate(args.gates)]
        zip_path = consensus_gate_submission(
            base_root,
            gate_roots,
            args.output_dir,
            args.zip_path,
            base_threshold=args.base_threshold,
            gate_threshold=args.gate_threshold,
            dilate_kernel=args.dilate_kernel,
        )
    print(zip_path)


if __name__ == "__main__":
    main()
