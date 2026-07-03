from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


MASK_SIZE = (448, 448)


@dataclass(frozen=True)
class BuildStats:
    threshold: float
    low_groups: int
    copied_masks: int
    zeroed_masks: int
    zip_path: Path


@dataclass(frozen=True)
class SubmissionStats:
    path: Path
    rows: int
    masks: int
    bad_zip_member: str | None
    csv_sha256: str
    score_min: float
    score_p01: float
    score_p05: float
    score_p10: float
    score_p25: float
    score_median: float
    score_p75: float
    score_p90: float
    score_p95: float
    score_p99: float
    score_max: float
    mask_mean: float
    mask_nonzero_frac: float
    zero_mask_count: int
    low_score_groups: int | None
    csv_matches_baseline: bool


def extract_if_zip(path: Path, work_dir: Path) -> Path:
    if path.suffix.lower() != ".zip":
        return path
    out = work_dir / path.stem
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


def read_scores(source_root: Path) -> list[dict[str, str]]:
    with (source_root / "submission.csv").open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build_low_score_gate_candidate(
    source_root: Path,
    output_dir: Path,
    zip_path: Path,
    score_threshold: float,
) -> BuildStats:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    if zip_path.exists():
        zip_path.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(source_root / "submission.csv", output_dir / "submission.csv")
    rows = read_scores(source_root)
    low_groups = {row["group_folder"] for row in rows if float(row["anomaly_score"]) <= score_threshold}

    src_masks = source_root / "predicted_masks"
    dst_masks = output_dir / "predicted_masks"
    copied_masks = 0
    zeroed_masks = 0
    for src in sorted(src_masks.rglob("*_mask.png")):
        rel = src.relative_to(src_masks)
        group = f"{rel.parts[0]}/{rel.parts[1]}"
        dst = dst_masks / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if group in low_groups:
            img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(src)
            cv2.imwrite(str(dst), np.zeros_like(img))
            zeroed_masks += 1
        else:
            shutil.copy2(src, dst)
            copied_masks += 1

    make_zip(output_dir, zip_path)
    return BuildStats(
        threshold=score_threshold,
        low_groups=len(low_groups),
        copied_masks=copied_masks,
        zeroed_masks=zeroed_masks,
        zip_path=zip_path,
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _percentiles(values: np.ndarray) -> list[float]:
    return [float(x) for x in np.percentile(values, [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100])]


def parse_lowgate_threshold(name: str) -> float | None:
    match = re.search(r"lowgate_([0-9]+p[0-9]+)", name)
    if match:
        return float(match.group(1).replace("p", "."))
    match = re.search(r"lowgate([0-9]{3})", name)
    if match:
        # Legacy names used lowgate001/002 for 0.01/0.02 thresholds.
        return int(match.group(1)) / 100.0
    return None


def analyze_submission(path: Path, baseline_csv_sha: str | None, sample_stride: int = 17) -> SubmissionStats:
    with zipfile.ZipFile(path) as zf:
        bad = zf.testzip()
        csv_data = zf.read("submission.csv")
        rows = list(csv.DictReader(line.decode("utf-8-sig") for line in csv_data.splitlines()))
        scores = np.asarray([float(row["anomaly_score"]) for row in rows], dtype=np.float64)
        mask_names = sorted(name for name in zf.namelist() if name.endswith("_mask.png"))
        means: list[float] = []
        nonzero: list[float] = []
        zero_count = 0
        for idx, name in enumerate(mask_names):
            if idx % max(1, sample_stride) != 0:
                continue
            data = np.frombuffer(zf.read(name), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(name)
            if img.shape != MASK_SIZE:
                img = cv2.resize(img, MASK_SIZE, interpolation=cv2.INTER_AREA)
            arr = img.astype(np.float32) / 255.0
            means.append(float(arr.mean()))
            nz = float((arr > 0).mean())
            nonzero.append(nz)
            if arr.max() <= 0:
                zero_count += 1
        score_pct = _percentiles(scores)
        csv_sha = sha256_bytes(csv_data)
        lowgate_threshold = parse_lowgate_threshold(path.name)
        low_score_groups = None
        if lowgate_threshold is not None:
            low_score_groups = int(sum(1 for row in rows if float(row["anomaly_score"]) <= lowgate_threshold))

        return SubmissionStats(
            path=path,
            rows=len(rows),
            masks=len(mask_names),
            bad_zip_member=bad,
            csv_sha256=csv_sha,
            score_min=score_pct[0],
            score_p01=score_pct[1],
            score_p05=score_pct[2],
            score_p10=score_pct[3],
            score_p25=score_pct[4],
            score_median=score_pct[5],
            score_p75=score_pct[6],
            score_p90=score_pct[7],
            score_p95=score_pct[8],
            score_p99=score_pct[9],
            score_max=score_pct[10],
            mask_mean=float(np.mean(means)) if means else 0.0,
            mask_nonzero_frac=float(np.mean(nonzero)) if nonzero else 0.0,
            zero_mask_count=zero_count * max(1, sample_stride),
            low_score_groups=low_score_groups,
            csv_matches_baseline=(baseline_csv_sha is None or csv_sha == baseline_csv_sha),
        )


def score_selftest_row(
    candidate: SubmissionStats,
    baseline: SubmissionStats,
    known_baseline_score: float,
    known_lowgate_score: float,
    known_lowgate_zeroed_groups: int,
) -> dict[str, str]:
    if candidate.bad_zip_member is not None or candidate.rows != baseline.rows or candidate.masks != baseline.masks:
        risk = "invalid"
    elif not candidate.csv_matches_baseline:
        risk = "high"
    else:
        mean_shift = abs(candidate.mask_mean - baseline.mask_mean)
        nz_shift = abs(candidate.mask_nonzero_frac - baseline.mask_nonzero_frac)
        if mean_shift <= 0.01 and nz_shift <= 0.02:
            risk = "low"
        elif mean_shift <= 0.08 and nz_shift <= 0.20:
            risk = "medium"
        else:
            risk = "high"

    improvement_per_group = (known_lowgate_score - known_baseline_score) / max(known_lowgate_zeroed_groups, 1)
    estimated_zeroed_groups = (
        float(candidate.low_score_groups)
        if candidate.low_score_groups is not None
        else max(0.0, (baseline.mask_nonzero_frac - candidate.mask_nonzero_frac) * 750.0)
    )
    if candidate.path.name == baseline.path.name:
        estimate = known_baseline_score
    elif candidate.low_score_groups == known_lowgate_zeroed_groups:
        estimate = known_lowgate_score
    elif candidate.csv_matches_baseline and risk in {"low", "medium"}:
        saturation = max(0.15, 1.0 - max(0.0, estimated_zeroed_groups - known_lowgate_zeroed_groups) / 80.0)
        estimate = known_baseline_score + improvement_per_group * estimated_zeroed_groups * saturation
    else:
        estimate = known_baseline_score - 1.0

    return {
        "candidate": candidate.path.name,
        "path": candidate.path.as_posix(),
        "official_score": "",
        "selftest_estimate": f"{estimate:.4f}",
        "risk_level": risk,
        "csv_matches_baseline": "yes" if candidate.csv_matches_baseline else "no",
        "rows": str(candidate.rows),
        "masks": str(candidate.masks),
        "bad_zip_member": candidate.bad_zip_member or "",
        "mask_mean": f"{candidate.mask_mean:.6f}",
        "mask_nonzero_frac": f"{candidate.mask_nonzero_frac:.6f}",
        "zero_mask_count_sampled_est": str(candidate.zero_mask_count),
        "low_score_groups": "" if candidate.low_score_groups is None else str(candidate.low_score_groups),
        "score_p01": f"{candidate.score_p01:.6f}",
        "score_p05": f"{candidate.score_p05:.6f}",
        "score_median": f"{candidate.score_median:.6f}",
        "note": "estimate calibrated from 74.3858 baseline and 74.4471 lowgate001; not official",
    }


def build_grid(args: argparse.Namespace) -> list[BuildStats]:
    with tempfile.TemporaryDirectory() as td:
        source_root = extract_if_zip(args.source, Path(td))
        stats: list[BuildStats] = []
        for threshold in args.thresholds:
            tag = str(threshold).replace(".", "p")
            output_dir = args.output_root / f"lowgate_{tag}"
            zip_path = args.submission_dir / f"submission_selftest_lowgate_{tag}.zip"
            stats.append(build_low_score_gate_candidate(source_root, output_dir, zip_path, threshold))
        return stats


def write_selftest(args: argparse.Namespace) -> list[dict[str, str]]:
    baseline = analyze_submission(args.baseline, baseline_csv_sha=None, sample_stride=args.sample_stride)
    rows: list[dict[str, str]] = []
    for candidate_path in args.candidates:
        candidate = analyze_submission(candidate_path, baseline.csv_sha256, sample_stride=args.sample_stride)
        rows.append(
            score_selftest_row(
                candidate=candidate,
                baseline=baseline,
                known_baseline_score=args.known_baseline_score,
                known_lowgate_score=args.known_lowgate_score,
                known_lowgate_zeroed_groups=args.known_lowgate_zeroed_groups,
            )
        )
    rows.sort(key=lambda row: (row["risk_level"] != "low", -float(row["selftest_estimate"])))
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build low-risk A-board candidates and self-test them without submissions.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_grid = sub.add_parser("build-grid")
    p_grid.add_argument("--source", type=Path, default=Path("submissions/submission_scoreonly_old99_dinov2_1.zip"))
    p_grid.add_argument("--thresholds", nargs="+", type=float, default=[0.005, 0.01, 0.015, 0.02, 0.03])
    p_grid.add_argument("--output-root", type=Path, default=Path("outputs/selftest_grid"))
    p_grid.add_argument("--submission-dir", type=Path, default=Path("submissions"))

    p_score = sub.add_parser("score")
    p_score.add_argument("--baseline", type=Path, default=Path("submissions/submission_scoreonly_old99_dinov2_1.zip"))
    p_score.add_argument("--candidates", nargs="+", type=Path, required=True)
    p_score.add_argument("--output-csv", type=Path, default=Path("outputs/selftest_grid/selftest_metrics.csv"))
    p_score.add_argument("--sample-stride", type=int, default=11)
    p_score.add_argument("--known-baseline-score", type=float, default=74.3858)
    p_score.add_argument("--known-lowgate-score", type=float, default=74.4471)
    p_score.add_argument("--known-lowgate-zeroed-groups", type=int, default=6)

    args = parser.parse_args()
    if args.cmd == "build-grid":
        for stat in build_grid(args):
            print(
                f"{stat.zip_path} threshold={stat.threshold} low_groups={stat.low_groups} "
                f"copied_masks={stat.copied_masks} zeroed_masks={stat.zeroed_masks}"
            )
    elif args.cmd == "score":
        rows = write_selftest(args)
        for row in rows:
            print(
                f"{row['candidate']} estimate={row['selftest_estimate']} risk={row['risk_level']} "
                f"csv={row['csv_matches_baseline']} mean={row['mask_mean']} nz={row['mask_nonzero_frac']}"
            )
        print(args.output_csv)


if __name__ == "__main__":
    main()
