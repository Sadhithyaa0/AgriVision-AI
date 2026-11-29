"""Reproducibly exercise a supplied hybrid artifact on real image files.

This script reports actual per-image outputs only. It does not make up labels,
confidence values, or aggregate performance metrics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

import cv2
import joblib
import numpy as np
import sklearn
import torch
import torchvision
from PIL import __version__ as pillow_version

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from ml.feature_extractor import FEATURE_DIM
from ml.model_loader import load_model_artifact, sha256_file
from services.image_validation import ImageValidationError, validate_image_bytes
from services.prediction_service import PredictionService

SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load a trusted AgriVision hybrid model and report actual predictions for supplied images."
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        default=REPOSITORY_ROOT / "models" / "best_model.joblib",
        help="Path to the trusted joblib artifact (default: models/best_model.joblib).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        action="append",
        default=[],
        help="Image to validate; may be supplied more than once.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        help="Recursively include JPG, PNG, and WebP images in this directory.",
    )
    parser.add_argument(
        "--labels-csv",
        type=Path,
        help="Optional CSV with columns image,label for independent ground-truth checks. No aggregate metrics are computed.",
    )
    parser.add_argument(
        "--require-class-coverage",
        action="store_true",
        help="Require labels-csv to include at least one supplied image for every artifact class.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for a JSON report. Defaults to stdout only.",
    )
    return parser.parse_args(argv)


def _collect_images(arguments: argparse.Namespace) -> list[Path]:
    images = list(arguments.image)
    if arguments.images_dir is not None:
        if not arguments.images_dir.is_dir():
            raise ValueError(f"Image directory does not exist: {arguments.images_dir}")
        images.extend(
            path for path in arguments.images_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        )
    unique = sorted({path.resolve() for path in images})
    if not unique:
        raise ValueError("Supply at least one --image or an --images-dir with supported images.")
    for path in unique:
        if not path.is_file():
            raise ValueError(f"Image file does not exist: {path}")
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(f"Unsupported image extension: {path}")
    return unique


def _read_labels(csv_path: Path | None) -> dict[Path, str]:
    if csv_path is None:
        return {}
    if not csv_path.is_file():
        raise ValueError(f"Labels CSV does not exist: {csv_path}")
    mapping: dict[Path, str] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"image", "label"}.issubset(reader.fieldnames):
            raise ValueError("Labels CSV must have 'image' and 'label' columns.")
        for row in reader:
            raw_image = (row.get("image") or "").strip()
            label = (row.get("label") or "").strip()
            if not raw_image or not label:
                raise ValueError("Every labels CSV row must contain an image path and class label.")
            sample_path = Path(raw_image)
            if not sample_path.is_absolute():
                sample_path = csv_path.parent / sample_path
            sample_path = sample_path.resolve()
            if sample_path in mapping:
                raise ValueError(f"Duplicate labels CSV entry for {sample_path}")
            mapping[sample_path] = label
    return mapping


def validate(arguments: argparse.Namespace) -> dict:
    artifact_path = arguments.artifact.resolve()
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Trusted hybrid artifact not found: {artifact_path}")
    images = _collect_images(arguments)
    expected_labels = _read_labels(arguments.labels_csv)
    artifact = load_model_artifact(artifact_path)
    classes = artifact["class_names"]
    if arguments.require_class_coverage:
        if not expected_labels:
            raise ValueError("--require-class-coverage needs a --labels-csv file.")
        supplied = {str(path) for path in images if path in expected_labels}
        missing_images = [str(path) for path in images if path not in expected_labels]
        if missing_images:
            raise ValueError(f"Ground-truth labels are missing for {len(missing_images)} supplied image(s).")
        present_classes = {expected_labels[Path(path)] for path in supplied}
        unknown_classes = present_classes.difference(classes)
        if unknown_classes:
            raise ValueError(f"Labels CSV contains class names not in the model: {sorted(unknown_classes)}")
        missing_classes = set(classes).difference(present_classes)
        if missing_classes:
            raise ValueError(f"Class coverage is incomplete; no sample supplied for: {sorted(missing_classes)}")

    service = PredictionService.from_loaded_artifact(artifact)
    samples: list[dict] = []
    for image_path in images:
        raw = image_path.read_bytes()
        try:
            validated = validate_image_bytes(raw)
        except ImageValidationError as exc:
            raise ImageValidationError(f"{image_path}: {exc}") from exc
        prediction = service.predict(validated)
        expected = expected_labels.get(image_path)
        if expected is not None and expected not in classes:
            raise ValueError(f"Ground-truth label for {image_path} is absent from class_names: {expected}")
        samples.append(
            {
                "image": str(image_path),
                "image_sha256": hashlib.sha256(raw).hexdigest(),
                "image_format": validated.image_format,
                "ground_truth_label": expected,
                "predicted_label": prediction.predicted_label,
                "matches_ground_truth": prediction.predicted_label == expected if expected is not None else None,
                "model_score_uncalibrated": prediction.model_score,
                "score_semantics": prediction.score_semantics,
            }
        )

    # Touch the artifact's actual persisted size/hash and important package
    # versions in the report to make a rerun auditable.
    artifact_bytes = artifact_path.stat().st_size
    return {
        "validation_type": "real artifact inference smoke check; no aggregate metrics computed",
        "artifact": {
            "path": str(artifact_path),
            "filename": artifact_path.name,
            "size_bytes": artifact_bytes,
            "sha256": sha256_file(artifact_path),
            "model_name": str(artifact.get("model_name") or "Classical ML pipeline"),
            "resnet_weights": "ResNet50_Weights.IMAGENET1K_V1",
            "feature_dim": FEATURE_DIM,
            "class_names": classes,
            "class_mapping": {str(index): name for index, name in enumerate(classes)},
            "feature_order": [
                "resnet50_imagenet1k_v1_gap_2048",
                "rgb_hist_8_bins_per_channel_24",
                "hsv_hist_8_bins_per_channel_24",
                "green_ratio",
                "yellow_ratio",
                "brown_ratio",
                "dark_ratio",
            ],
        },
        "runtime": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "pillow": pillow_version,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "sample_count": len(samples),
        "samples": samples,
    }


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _arguments(argv)
    try:
        report = validate(arguments)
    except Exception as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        return 2
    payload = json.dumps(report, indent=2, ensure_ascii=False)
    if arguments.output:
        output = arguments.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
        print(f"Validation report saved: {output}")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
