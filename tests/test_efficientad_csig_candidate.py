from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import efficientad_csig_candidate as eff


def _write_image(path: Path, value: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((16, 16, 3), value, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def _build_tiny_csig(root: Path) -> tuple[Path, Path]:
    train_root = root / "Train"
    test_root = root / "Test_A"
    for cls in ["class_a", "class_b"]:
        for sample in ["S0001", "S0002"]:
            for view in range(5):
                _write_image(train_root / cls / sample / f"{view}.png", value=10 + view)
        for sample in ["S0101", "S0102"]:
            for view in range(5):
                _write_image(test_root / cls / sample / f"{view}.png", value=20 + view)
    return train_root, test_root


def test_make_efficientad_kwargs_uses_official_penalty_dir_instead_of_imagenette(tmp_path: Path) -> None:
    penalty_dir = tmp_path / "official_penalty"
    kwargs = eff.make_efficientad_kwargs(max_steps=17, teacher_out_channels=384, imagenet_dir=penalty_dir)

    assert kwargs["imagenet_dir"] == penalty_dir
    assert str(kwargs["imagenet_dir"]) != "./datasets/imagenette"
    assert kwargs["trainer_arguments"]["max_steps"] == 17
    assert kwargs["model_size"] == "small"
    assert kwargs["teacher_out_channels"] == 384


def test_default_cli_max_steps_and_gamma_match_full_candidate_defaults() -> None:
    parser = eff.build_arg_parser()

    args = parser.parse_args(
        [
            "--train-root",
            "Train",
            "--test-root",
            "Test_A",
        ]
    )

    assert args.max_steps == 2000
    assert args.mask_gamma == 1.0
    assert args.global_hi_multiplier == 8.0
    assert args.normal_score_threshold < -1e8


def test_select_classes_supports_smoke_limit(tmp_path: Path) -> None:
    train_root, test_root = _build_tiny_csig(tmp_path)
    manifest = eff.build_manifest(train_root, test_root)

    assert eff.select_classes(manifest, smoke_classes=1) == ["class_a"]
    assert eff.select_classes(manifest, smoke_classes=0) == ["class_a", "class_b"]


def test_first_existing_attr_does_not_boolean_evaluate_tensor_like_values() -> None:
    class TensorLike:
        def __bool__(self) -> bool:
            raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")

    class Batch:
        anomaly_map = TensorLike()

    assert isinstance(eff.first_existing_attr(Batch(), "anomaly_map", "anomaly_maps"), TensorLike)


def test_disable_efficientad_internal_normalization_zeroes_quantiles() -> None:
    class TensorLike:
        def __init__(self) -> None:
            self.data = self
            self.value = 1.0

        def zero_(self) -> None:
            self.value = 0.0

    class Inner:
        def __init__(self) -> None:
            self.quantiles = {"qa_st": TensorLike(), "qb_st": TensorLike()}

    class Model:
        def __init__(self) -> None:
            self.model = Inner()

    model = Model()

    assert eff.disable_efficientad_internal_normalization(model) is True
    assert [value.value for value in model.model.quantiles.values()] == [0.0, 0.0]


def test_penalty_items_for_class_use_other_classes_when_available(tmp_path: Path) -> None:
    train_root, test_root = _build_tiny_csig(tmp_path)
    manifest = eff.build_manifest(train_root, test_root)

    penalty_items = eff.penalty_items_for_class(manifest.train_images, "class_a")

    assert penalty_items
    assert {item.class_name for item in penalty_items} == {"class_b"}


def test_penalty_items_fall_back_to_own_class_when_no_other_class(tmp_path: Path) -> None:
    train_root, test_root = _build_tiny_csig(tmp_path)
    manifest = eff.build_manifest(train_root, test_root)
    class_a_items = [item for item in manifest.train_images if item.class_name == "class_a"]

    penalty_items = eff.penalty_items_for_class(class_a_items, "class_a")

    assert penalty_items == class_a_items


def test_compute_class_global_hi_uses_low_score_groups_only(tmp_path: Path) -> None:
    train_root, test_root = _build_tiny_csig(tmp_path)
    manifest = eff.build_manifest(train_root, test_root)
    predictions: list[eff.PredictionRecord] = []
    for item in manifest.test_views:
        value = 1.0 if item.sample_id == "S0101" else 100.0
        predictions.append(eff.PredictionRecord(item=item, score=value, anomaly_map=np.full((4, 4), value, np.float32)))
    source_scores = {
        "class_a/S0101": 0.01,
        "class_a/S0102": 0.99,
        "class_b/S0101": 0.02,
        "class_b/S0102": 0.98,
    }

    class_hi = eff.compute_class_global_hi(predictions, source_scores=source_scores, low_group_fraction=0.5)

    assert class_hi["class_a"] == 1.0
    assert class_hi["class_b"] == 1.0


def test_normalize_map_uses_global_hi_without_per_image_p50_subtraction() -> None:
    arr = np.array([[4.0, 4.0], [4.0, 5.0]], dtype=np.float32)

    mask = eff._normalize_map(arr, global_hi=10.0, gamma=1.0, output_size=(2, 2))

    assert int(mask.min()) >= 100
    assert int(mask.max()) <= 128


def test_global_hi_multiplier_brightens_masks_without_changing_scores(tmp_path: Path) -> None:
    train_root, test_root = _build_tiny_csig(tmp_path)
    manifest = eff.build_manifest(train_root, test_root)
    item = manifest.test_views[0]
    out_dir = tmp_path / "out"
    zip_path = tmp_path / "efficientad.zip"
    predictions = [eff.PredictionRecord(item=item, score=1.0, anomaly_map=np.full((4, 4), 10.0, np.float32))]

    eff.write_submission_from_predictions(
        manifest=manifest,
        predictions=predictions,
        output_dir=out_dir,
        zip_path=zip_path,
        score_source_csv=None,
        mask_hi_percentile=99.5,
        mask_gamma=1.0,
        global_hi_multiplier=0.5,
    )

    mask = cv2.imread(str(out_dir / f"predicted_masks/{item.class_name}/{item.sample_id}/{item.view}_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert int(mask.max()) == 255


def test_write_prediction_outputs_and_submit_zip_are_sparse(tmp_path: Path) -> None:
    train_root, test_root = _build_tiny_csig(tmp_path)
    manifest = eff.build_manifest(train_root, test_root)
    out_dir = tmp_path / "out"
    zip_path = tmp_path / "efficientad.zip"

    predictions: list[eff.PredictionRecord] = []
    for item in manifest.test_views:
        arr = np.zeros((8, 8), dtype=np.float32)
        if item.sample_id == "S0102":
            arr[3:5, 3:5] = 3.0
        predictions.append(eff.PredictionRecord(item=item, score=float(arr.max()), anomaly_map=arr))

    eff.write_submission_from_predictions(
        manifest=manifest,
        predictions=predictions,
        output_dir=out_dir,
        zip_path=zip_path,
        score_source_csv=None,
        mask_hi_percentile=100.0,
        mask_gamma=1.0,
        normal_score_threshold=0.1,
    )

    with (out_dir / "submission.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    scores = {row["group_folder"]: float(row["anomaly_score"]) for row in rows}
    assert scores["class_a/S0101"] == 0.0
    assert scores["class_a/S0102"] > 0.9

    normal = cv2.imread(str(out_dir / "predicted_masks/class_a/S0101/0_mask.png"), cv2.IMREAD_GRAYSCALE)
    abnormal = cv2.imread(str(out_dir / "predicted_masks/class_a/S0102/0_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert normal.shape == (448, 448)
    assert int(normal.max()) == 0
    assert int(abnormal.max()) == 255
    assert float((abnormal > 0).mean()) < 0.30

    assert zip_path.exists()
