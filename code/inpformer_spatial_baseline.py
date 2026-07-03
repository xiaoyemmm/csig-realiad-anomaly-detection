from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MASK_SIZE = (448, 448)
VIEWS = range(5)


@dataclass(frozen=True)
class MapItem:
    cls: str
    sample: str
    view: int
    path: Path

    @property
    def group(self) -> str:
        return f"{self.cls}/{self.sample}"


def compute_spatial_baseline(maps: list[np.ndarray], blur_sigma: float) -> tuple[np.ndarray, np.ndarray]:
    if not maps:
        raise ValueError("need at least one map to compute spatial baseline")
    stack = np.stack([m.astype(np.float32, copy=False) for m in maps], axis=0)
    baseline = np.median(stack, axis=0).astype(np.float32)
    mad = np.median(np.abs(stack - baseline[None, ...]), axis=0).astype(np.float32)
    if blur_sigma > 0:
        baseline = cv2.GaussianBlur(baseline, (0, 0), sigmaX=blur_sigma)
        mad = cv2.GaussianBlur(mad, (0, 0), sigmaX=blur_sigma)
    return baseline, mad


def subtract_spatial_baseline(
    anomaly_map: np.ndarray,
    baseline: np.ndarray,
    mad: np.ndarray,
    mad_alpha: float,
) -> np.ndarray:
    residual = anomaly_map.astype(np.float32, copy=False) - baseline - float(mad_alpha) * mad
    return np.clip(residual, 0.0, None)


def gate_weight(score: float, zero_below: float, full_above: float, gamma: float) -> float:
    if score <= zero_below:
        return 0.0
    if score >= full_above:
        return 1.0
    t = (score - zero_below) / max(full_above - zero_below, 1e-6)
    return float(t ** gamma)


def _extract_if_zip(path: Path, work_dir: Path) -> Path:
    if path.suffix.lower() != ".zip":
        return path
    out = work_dir / path.stem
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as zf:
        zf.extractall(out)
    return out


def read_scores(score_source: Path, work_dir: Path | None = None) -> tuple[dict[str, float], Path]:
    if score_source.suffix.lower() == ".zip":
        if work_dir is None:
            raise ValueError("work_dir is required when reading a zip score source")
        root = _extract_if_zip(score_source, work_dir)
    else:
        root = score_source
    csv_path = root / "submission.csv"
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        scores = {r["group_folder"]: float(r["anomaly_score"]) for r in csv.DictReader(f)}
    return scores, root


def read_scores_from_zip(score_zip: Path) -> dict[str, float]:
    with zipfile.ZipFile(score_zip) as zf:
        with zf.open("submission.csv") as f:
            return {r["group_folder"]: float(r["anomaly_score"]) for r in csv.DictReader(io.TextIOWrapper(f))}


def discover_maps(maps_root: Path) -> list[MapItem]:
    items: list[MapItem] = []
    for cls_dir in sorted(maps_root.iterdir()):
        if not cls_dir.is_dir():
            continue
        for sample_dir in sorted(cls_dir.iterdir()):
            if not sample_dir.is_dir():
                continue
            for npy_path in sorted(sample_dir.glob("*.npy")):
                try:
                    view = int(npy_path.stem)
                except ValueError:
                    continue
                items.append(MapItem(cls=cls_dir.name, sample=sample_dir.name, view=view, path=npy_path))
    return items


def _normal_groups_for_class(scores: dict[str, float], cls: str, fraction: float) -> set[str]:
    rows = [(group, score) for group, score in scores.items() if group.startswith(f"{cls}/")]
    if not rows:
        return set()
    rows.sort(key=lambda x: x[1])
    keep = max(1, int(np.ceil(len(rows) * fraction)))
    return {group for group, _ in rows[:keep]}


def build_baselines(
    items: list[MapItem],
    scores: dict[str, float],
    normal_fraction: float,
    blur_sigma: float,
) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray, set[str]]]:
    by_key: dict[tuple[str, int], list[MapItem]] = {}
    normal_by_class: dict[str, set[str]] = {}
    for item in items:
        by_key.setdefault((item.cls, item.view), []).append(item)
        normal_by_class.setdefault(item.cls, _normal_groups_for_class(scores, item.cls, normal_fraction))

    baselines: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, set[str]]] = {}
    for key, group_items in by_key.items():
        normal_groups = normal_by_class.get(key[0], set())
        selected = [item for item in group_items if item.group in normal_groups]
        if not selected:
            selected = group_items
        maps = [np.load(item.path).astype(np.float32) for item in selected]
        baseline, mad = compute_spatial_baseline(maps, blur_sigma=blur_sigma)
        baselines[key] = (baseline, mad, {item.group for item in selected})
    return baselines


def compute_scales(
    items: list[MapItem],
    baselines: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, set[str]]],
    mad_alpha: float,
    norm_hi_pct: float,
    norm_scale: float,
    sample_stride: int,
) -> dict[tuple[str, int], float]:
    by_key: dict[tuple[str, int], list[MapItem]] = {}
    for item in items:
        by_key.setdefault((item.cls, item.view), []).append(item)

    scales: dict[tuple[str, int], float] = {}
    for key, group_items in by_key.items():
        baseline, mad, normal_groups = baselines[key]
        vals = []
        selected = [item for item in group_items if item.group in normal_groups] or group_items
        for item in selected:
            residual = subtract_spatial_baseline(np.load(item.path), baseline, mad, mad_alpha)
            vals.append(residual.ravel()[::sample_stride])
        merged = np.concatenate(vals) if vals else np.array([1.0], dtype=np.float32)
        hi = float(np.percentile(merged, norm_hi_pct)) * float(norm_scale)
        if hi <= 1e-8:
            hi = float(np.percentile(merged, 99.9)) * float(norm_scale)
        scales[key] = max(hi, 1e-6)
    return scales


def write_candidate(
    maps_root: Path,
    score_source: Path,
    output_dir: Path,
    zip_path: Path,
    normal_fraction: float,
    baseline_blur_sigma: float,
    mad_alpha: float,
    norm_hi_pct: float,
    norm_scale: float,
    gamma: float,
    gate_zero_below: float,
    gate_full_above: float,
    gate_gamma: float,
    mask_blur_sigma: float,
    sample_stride: int,
) -> Path:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    masks_root = output_dir / "predicted_masks"
    masks_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        scores, score_root = read_scores(score_source, Path(td))
        shutil.copy2(score_root / "submission.csv", output_dir / "submission.csv")

    items = discover_maps(maps_root)
    if not items:
        raise FileNotFoundError(f"no .npy maps found under {maps_root}")

    baselines = build_baselines(
        items,
        scores=scores,
        normal_fraction=normal_fraction,
        blur_sigma=baseline_blur_sigma,
    )
    scales = compute_scales(
        items,
        baselines=baselines,
        mad_alpha=mad_alpha,
        norm_hi_pct=norm_hi_pct,
        norm_scale=norm_scale,
        sample_stride=sample_stride,
    )

    meta = {
        "normal_fraction": normal_fraction,
        "baseline_blur_sigma": baseline_blur_sigma,
        "mad_alpha": mad_alpha,
        "norm_hi_pct": norm_hi_pct,
        "norm_scale": norm_scale,
        "gamma": gamma,
        "gate_zero_below": gate_zero_below,
        "gate_full_above": gate_full_above,
        "gate_gamma": gate_gamma,
        "mask_blur_sigma": mask_blur_sigma,
        "scales": {f"{k[0]}__{k[1]}": v for k, v in scales.items()},
    }
    (output_dir / "spatial_baseline_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    for item in items:
        baseline, mad, _ = baselines[(item.cls, item.view)]
        residual = subtract_spatial_baseline(np.load(item.path), baseline, mad, mad_alpha)
        norm = np.clip(residual / scales[(item.cls, item.view)], 0.0, 1.0)
        if gamma != 1.0:
            norm = np.power(norm, gamma)
        if norm.shape != MASK_SIZE:
            norm = cv2.resize(norm, MASK_SIZE, interpolation=cv2.INTER_CUBIC)
        if mask_blur_sigma > 0:
            norm = cv2.GaussianBlur(norm, (0, 0), sigmaX=mask_blur_sigma)
        score = scores.get(item.group, 0.0)
        weight = gate_weight(score, gate_zero_below, gate_full_above, gate_gamma)
        heat = np.clip(norm * weight * 255.0, 0, 255).astype(np.uint8)
        out_sample = masks_root / item.cls / item.sample
        out_sample.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_sample / f"{item.view}_mask.png"), heat)

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        zf.write(output_dir / "submission.csv", "submission.csv")
        for mask_path in sorted(masks_root.rglob("*_mask.png")):
            zf.write(mask_path, mask_path.relative_to(output_dir).as_posix())
    return zip_path


def submission_metrics(zip_path: Path, score_source: Path) -> dict[str, dict[str, float]]:
    with tempfile.TemporaryDirectory() as td:
        scores, _ = read_scores(score_source, Path(td))

    group_stats: dict[str, dict[str, list[float]]] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if not name.startswith("predicted_masks/") or not name.endswith("_mask.png"):
                continue
            parts = name.split("/")
            if len(parts) < 4:
                continue
            group = f"{parts[1]}/{parts[2]}"
            arr = cv2.imdecode(np.frombuffer(zf.read(name), np.uint8), cv2.IMREAD_GRAYSCALE)
            if arr is None:
                continue
            d = group_stats.setdefault(
                group,
                {"max": [], "mean": [], "p95": [], "p99": [], "d64": [], "d128": [], "d200": []},
            )
            d["max"].append(float(arr.max()))
            d["mean"].append(float(arr.mean()))
            d["p95"].append(float(np.percentile(arr, 95)))
            d["p99"].append(float(np.percentile(arr, 99)))
            d["d64"].append(float((arr > 64).mean() * 100.0))
            d["d128"].append(float((arr > 128).mean() * 100.0))
            d["d200"].append(float((arr > 200).mean() * 100.0))

    matched = [g for g in group_stats if g in scores]
    sv = np.array([scores[g] for g in matched], dtype=np.float32)
    split = float(np.percentile(sv, 50)) if len(sv) else 0.0
    out: dict[str, dict[str, float]] = {}
    for metric in ["max", "mean", "p95", "p99", "d64", "d128", "d200"]:
        vals = np.array(
            [
                max(group_stats[g][metric]) if metric in {"max", "p95", "p99"} else np.mean(group_stats[g][metric])
                for g in matched
            ],
            dtype=np.float32,
        )
        low = vals[sv < split]
        high = vals[sv >= split]
        out[metric] = {
            "low_mean": float(low.mean()) if len(low) else 0.0,
            "high_mean": float(high.mean()) if len(high) else 0.0,
            "ratio": float(high.mean() / max(low.mean(), 1e-9)) if len(low) and len(high) else 0.0,
        }
    out["_summary"] = {
        "groups": float(len(matched)),
        "score_split": split,
        "all_black_pct": float(
            np.mean([max(group_stats[g]["max"]) == 0 for g in matched]) * 100.0
        )
        if matched
        else 0.0,
    }
    return out


def print_metrics(metrics: dict[str, dict[str, float]]) -> None:
    summary = metrics.get("_summary", {})
    print(
        f"groups={summary.get('groups', 0):.0f} "
        f"score_split={summary.get('score_split', 0):.6f} "
        f"all_black_pct={summary.get('all_black_pct', 0):.1f}"
    )
    for metric in ["max", "mean", "p95", "p99", "d64", "d128", "d200"]:
        row = metrics[metric]
        print(
            f"{metric:>4}: low={row['low_mean']:8.3f} "
            f"high={row['high_mean']:8.3f} ratio={row['ratio']:5.2f}x"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert INP-Former raw .npy maps to CSIG masks using per-class/view spatial baseline subtraction."
    )
    parser.add_argument("--maps-root", type=Path, required=True)
    parser.add_argument("--score-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--zip-path", type=Path, required=True)
    parser.add_argument("--normal-fraction", type=float, default=0.50)
    parser.add_argument("--baseline-blur-sigma", type=float, default=5.0)
    parser.add_argument("--mad-alpha", type=float, default=1.0)
    parser.add_argument("--norm-hi-pct", type=float, default=99.8)
    parser.add_argument("--norm-scale", type=float, default=2.0)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--gate-zero-below", type=float, default=0.10)
    parser.add_argument("--gate-full-above", type=float, default=0.35)
    parser.add_argument("--gate-gamma", type=float, default=1.0)
    parser.add_argument("--mask-blur-sigma", type=float, default=0.8)
    parser.add_argument("--sample-stride", type=int, default=4)
    args = parser.parse_args()

    zip_path = write_candidate(
        maps_root=args.maps_root,
        score_source=args.score_source,
        output_dir=args.output_dir,
        zip_path=args.zip_path,
        normal_fraction=args.normal_fraction,
        baseline_blur_sigma=args.baseline_blur_sigma,
        mad_alpha=args.mad_alpha,
        norm_hi_pct=args.norm_hi_pct,
        norm_scale=args.norm_scale,
        gamma=args.gamma,
        gate_zero_below=args.gate_zero_below,
        gate_full_above=args.gate_full_above,
        gate_gamma=args.gate_gamma,
        mask_blur_sigma=args.mask_blur_sigma,
        sample_stride=max(1, args.sample_stride),
    )
    print(zip_path)
    print_metrics(submission_metrics(zip_path, args.score_source))


if __name__ == "__main__":
    main()
