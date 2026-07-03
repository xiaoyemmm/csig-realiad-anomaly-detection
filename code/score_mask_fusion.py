from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path


def _extract_if_zip(path: Path, work_dir: Path, name: str) -> Path:
    if path.suffix.lower() != ".zip":
        return path
    out = work_dir / name
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as zf:
        zf.extractall(out)
    return out


def make_zip(output_dir: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        zf.write(output_dir / "submission.csv", "submission.csv")
        for mask_path in sorted((output_dir / "predicted_masks").rglob("*_mask.png")):
            zf.write(mask_path, mask_path.relative_to(output_dir).as_posix())


def fuse_score_and_masks(score_source: Path, mask_source: Path, output_dir: Path, zip_path: Path) -> Path:
    if not (score_source / "submission.csv").exists():
        raise FileNotFoundError(score_source / "submission.csv")
    if not (mask_source / "predicted_masks").exists():
        raise FileNotFoundError(mask_source / "predicted_masks")

    output_dir.mkdir(parents=True, exist_ok=True)
    masks_out = output_dir / "predicted_masks"
    if masks_out.exists():
        shutil.rmtree(masks_out)
    shutil.copy2(score_source / "submission.csv", output_dir / "submission.csv")
    shutil.copytree(mask_source / "predicted_masks", masks_out)
    make_zip(output_dir, zip_path)
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a CSIG submission using CSV scores from one candidate and masks from another."
    )
    parser.add_argument("--score-source", type=Path, required=True, help="output dir or zip providing submission.csv")
    parser.add_argument("--mask-source", type=Path, required=True, help="output dir or zip providing predicted_masks/")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--zip-path", type=Path, required=True)
    args = parser.parse_args()

    import tempfile

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        score_root = _extract_if_zip(args.score_source, work, "score")
        mask_root = _extract_if_zip(args.mask_source, work, "mask")
        zip_path = fuse_score_and_masks(score_root, mask_root, args.output_dir, args.zip_path)
    print(zip_path)


if __name__ == "__main__":
    main()
