"""One-time pre-resize cache for CSIG images (the real fix for GPU starvation).

The competition images are 3599x3599. Decoding them every epoch on CPU starves
the GPU (the classic "only 40% utilization" symptom). This script resizes every
image once into a mirror directory of small images, so the DataLoader workers
decode ~512px files instead of 3600px files.

Run once for Train and once for Test_A, then point --data_path at the cache:

    python csig_prep_resize.py --src /path/to/Train/Train  --dst /path/to/Train_512  --size 512
    python csig_prep_resize.py --src /path/to/Test_A/Test_A --dst /path/to/Test_A_512 --size 512

Layout (class/Sxxxx/view.png) is preserved exactly, so the datasets work
unchanged. Use --size >= your training image_size (default train is 448, so 512
keeps headroom for Resize+CenterCrop). Parallelised across processes.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

VIEWS = range(5)


def find_jobs(src: Path, dst: Path):
    jobs = []
    for class_dir in sorted(p for p in src.iterdir() if p.is_dir()):
        for sample_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
            for v in VIEWS:
                sp = sample_dir / f"{v}.png"
                if sp.exists():
                    dp = dst / class_dir.name / sample_dir.name / f"{v}.png"
                    jobs.append((str(sp), str(dp)))
    return jobs


def resize_one(args):
    src, dst, size = args
    if os.path.exists(dst):
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    img = Image.open(src).convert("RGB").resize((size, size), Image.BICUBIC)
    img.save(dst, "PNG")
    return 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    args = parser.parse_args()

    jobs = [(s, d, args.size) for s, d in find_jobs(args.src, args.dst)]
    print(f"{len(jobs)} images -> {args.dst} @ {args.size}px, workers={args.workers}")
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(resize_one, j) for j in jobs]
        for i, f in enumerate(as_completed(futures)):
            done += f.result()
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(jobs)}")
    print(f"done. newly written={done} (rest already cached)")


if __name__ == "__main__":
    main()
