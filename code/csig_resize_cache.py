from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class CacheSummary:
    total: int
    written: int
    seconds: float


def _looks_like_class_root(path: Path) -> bool:
    if not path.is_dir():
        return False
    for class_dir in path.iterdir():
        if not class_dir.is_dir():
            continue
        for sample_dir in class_dir.iterdir():
            if sample_dir.is_dir() and any((sample_dir / f"{view}.png").exists() for view in range(5)):
                return True
    return False


def resolve_split_root(extracted_root: Path, split: str) -> Path:
    nested = extracted_root / split / split
    flat = extracted_root / split
    if _looks_like_class_root(nested):
        return nested
    if _looks_like_class_root(flat):
        return flat
    if nested.exists():
        return nested
    return flat


def _iter_images(split_root: Path) -> Iterable[Path]:
    for class_dir in sorted(p for p in split_root.iterdir() if p.is_dir()):
        for sample_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            for image_path in sorted(p for p in sample_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
                yield image_path


def _resize_one(job: tuple[str, str, int, bool]) -> int:
    src_s, dst_s, size, overwrite = job
    src = Path(src_s)
    dst = Path(dst_s)
    if dst.exists() and not overwrite:
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"failed to read image: {src}")
    resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(dst), resized):
        raise ValueError(f"failed to write image: {dst}")
    return 1


def build_cache(
    *,
    extracted_root: Path,
    output_extracted_root: Path,
    size: int = 512,
    workers: int = os.cpu_count() or 8,
    splits: tuple[str, ...] = ("Train", "Test_A"),
    overwrite: bool = False,
) -> CacheSummary:
    jobs: list[tuple[str, str, int, bool]] = []
    for split in splits:
        split_root = resolve_split_root(extracted_root, split)
        output_split_root = output_extracted_root / split / split
        for src in _iter_images(split_root):
            dst = output_split_root / src.relative_to(split_root)
            jobs.append((str(src), str(dst.with_suffix(".png")), size, overwrite))

    started = time.perf_counter()
    written = 0
    if workers <= 1:
        for job in jobs:
            written += _resize_one(job)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_resize_one, job) for job in jobs]
            for index, future in enumerate(as_completed(futures), start=1):
                written += future.result()
                if index % 500 == 0:
                    print(f"  resized {index}/{len(jobs)}")
    return CacheSummary(total=len(jobs), written=written, seconds=time.perf_counter() - started)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a 512px CSIG image cache to prevent GPU starvation.")
    parser.add_argument("--extracted-root", type=Path, required=True, help="Root containing Train and Test_A.")
    parser.add_argument("--output-extracted-root", type=Path, required=True, help="Output root that will contain Train/Train and Test_A/Test_A.")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    summary = build_cache(
        extracted_root=args.extracted_root,
        output_extracted_root=args.output_extracted_root,
        size=args.size,
        workers=args.workers,
        overwrite=args.overwrite,
    )
    ips = summary.total / summary.seconds if summary.seconds > 0 else 0.0
    print(
        f"cache_root={args.output_extracted_root} "
        f"total={summary.total} written={summary.written} "
        f"elapsed={summary.seconds:.2f}s throughput={ips:.1f} img/s"
    )


if __name__ == "__main__":
    main()
