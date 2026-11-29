from __future__ import annotations

import io
import hashlib
import os
import zipfile

import joblib
import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

from ml.feature_extractor import FEATURE_DIM, FeatureExtractor, handcrafted_colour_features
from ml.hybrid_predictor import HybridPredictor
from ml.model_loader import ModelArtifactError, load_model_artifact, resolve_model_path
from ml.preprocessing import IMAGENET_MEAN, IMAGENET_STD, RESNET_INPUT_SIZE, preprocess_resnet_image
from services.image_validation import ImageValidationError, validate_image_bytes


class FixedBackbone(torch.nn.Module):
    def forward(self, batch):
        return torch.ones((batch.shape[0], 2048), dtype=batch.dtype, device=batch.device)


class FakePipeline:
    n_features_in_ = FEATURE_DIM
    classes_ = np.asarray([0, 1])

    def predict(self, features):
        assert features.shape == (1, FEATURE_DIM)
        return np.asarray([1])

    def predict_proba(self, features):
        return np.asarray([[0.2, 0.8]])


class FixedExtractor:
    def extract(self, image):
        return np.zeros(FEATURE_DIM, dtype=np.float32)


class InvalidScorePipeline(FakePipeline):
    def predict_proba(self, features):
        return np.asarray([[0.2, 0.6]])


def png_bytes(image: Image.Image | None = None) -> bytes:
    image = image or Image.new("RGB", (19, 13), (25, 120, 35))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_feature_extraction_dimension_and_order():
    image = Image.new("RGB", (19, 13), (25, 120, 35))
    features = FeatureExtractor(device="cpu", backbone=FixedBackbone()).extract(image)
    assert features.shape == (2100,)
    assert features.dtype == np.float32
    assert np.array_equal(features[:2048], np.ones(2048, dtype=np.float32))
    assert handcrafted_colour_features(image).shape == (52,)
    assert np.array_equal(features[2048:], handcrafted_colour_features(image))


def test_preprocessing_matches_reference_resize_and_normalization():
    image = Image.new("RGB", (31, 17), (110, 40, 210))
    expected = transforms.Compose(
        [
            transforms.Resize((RESNET_INPUT_SIZE, RESNET_INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )(image)
    actual = preprocess_resnet_image(image)
    assert actual.shape == (3, 224, 224)
    assert torch.equal(actual, expected)
    assert image.size == (31, 17)  # color features continue to use original pixels


def test_artifact_class_mapping_and_prediction_report(tmp_path):
    artifact_path = tmp_path / "trusted-model.joblib"
    joblib.dump(
        {
            "pipeline": FakePipeline(),
            "class_names": ["Apple___healthy", "Apple___Apple_scab"],
            "model_name": "Test classifier",
            "feature_dim": FEATURE_DIM,
        },
        artifact_path,
    )
    artifact = load_model_artifact(artifact_path)
    result = HybridPredictor(artifact, FixedExtractor()).predict(Image.new("RGB", (4, 4)))
    assert result.predicted_label == "Apple___Apple_scab"
    assert result.crop == "Apple"
    assert result.condition == "Apple scab"
    assert result.model_score == pytest.approx(0.8)
    assert "not a field-diagnosis probability" in result.score_semantics


def test_class_mapping_mismatch_is_rejected(tmp_path):
    artifact_path = tmp_path / "bad-mapping.joblib"
    pipeline = FakePipeline()
    pipeline.classes_ = np.asarray([0, 2])
    joblib.dump(
        {"pipeline": pipeline, "class_names": ["Apple___healthy", "Apple___scab"], "feature_dim": FEATURE_DIM},
        artifact_path,
    )
    with pytest.raises(ModelArtifactError, match="class indexes"):
        load_model_artifact(artifact_path)


def test_artifact_feature_dimension_is_validated(tmp_path):
    artifact_path = tmp_path / "wrong-dimension.joblib"
    joblib.dump(
        {"pipeline": FakePipeline(), "class_names": ["healthy", "scab"], "feature_dim": 1999},
        artifact_path,
    )
    with pytest.raises(ModelArtifactError, match="feature_dim"):
        load_model_artifact(artifact_path)


def test_missing_model_artifact_returns_none(tmp_path):
    assert resolve_model_path(local_path=tmp_path / "missing.joblib", url="", expected_sha256="") is None


def test_model_loading_error_is_friendly(tmp_path):
    path = tmp_path / "not-a-model.joblib"
    path.write_bytes(b"not a joblib artifact")
    with pytest.raises(ModelArtifactError, match="deserialize"):
        load_model_artifact(path)


def test_remote_model_download_requires_https_and_verified_sha(monkeypatch):
    import ml.model_loader as loader

    payload = b"reviewed model bytes"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(loader.urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(payload))
    result = resolve_model_path(url="https://models.example.test/model.joblib", expected_sha256=digest)
    assert result is not None
    try:
        assert result.read_bytes() == payload
        assert loader.sha256_file(result) == digest
    finally:
        result.unlink(missing_ok=True)
    with pytest.raises(ModelArtifactError, match="HTTPS"):
        resolve_model_path(url="http://models.example.test/model.joblib", expected_sha256=digest)
    with pytest.raises(ModelArtifactError, match="does not match"):
        resolve_model_path(
            url="https://models.example.test/other.joblib",
            expected_sha256="0" * 64,
        )


def _zip_model(payload: bytes, member_name: str = "best_model.joblib", extra: tuple[str, bytes] | None = None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member_name, payload)
        if extra is not None:
            archive.writestr(extra[0], extra[1])
    return buffer.getvalue()


def test_remote_zip_download_extracts_model_and_verifies_extracted_digest(monkeypatch):
    import ml.model_loader as loader

    payload = b"reviewed model bytes"
    archive_bytes = _zip_model(payload)
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(loader.urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(archive_bytes))

    result = resolve_model_path(
        url="https://github.com/example/release/download/v1/best_model.zip",
        expected_sha256=digest,
    )

    try:
        assert result.name == f"best_model-{digest}.joblib"
        assert result.read_bytes() == payload
        assert loader.sha256_file(result) == digest
    finally:
        result.unlink(missing_ok=True)


@pytest.mark.parametrize(
    "archive_bytes",
    [
        _zip_model(b"model", "../best_model.joblib"),
        _zip_model(b"model", "folder/best_model.joblib"),
        _zip_model(b"model", extra=("unexpected.txt", b"extra")),
    ],
    ids=["path-traversal", "nested-layout", "extra-member"],
)
def test_remote_zip_rejects_unsafe_or_unexpected_layout(monkeypatch, tmp_path, archive_bytes):
    import ml.model_loader as loader

    monkeypatch.setattr(loader.urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(archive_bytes))
    monkeypatch.setattr(loader.tempfile, "gettempdir", lambda: str(tmp_path))
    with pytest.raises(ModelArtifactError, match="exactly one file|root"):
        resolve_model_path(url="https://models.example.test/best_model.zip", expected_sha256="0" * 64)


def test_remote_zip_checksum_mismatch_is_rejected(monkeypatch, tmp_path):
    import ml.model_loader as loader

    archive_bytes = _zip_model(b"different model bytes")
    monkeypatch.setattr(loader.urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(archive_bytes))
    monkeypatch.setattr(loader.tempfile, "gettempdir", lambda: str(tmp_path))
    with pytest.raises(ModelArtifactError, match="does not match"):
        resolve_model_path(url="https://models.example.test/best_model.zip", expected_sha256="0" * 64)
    assert list((tmp_path / "agrivision" / "hybrid").iterdir()) == []


def test_remote_invalid_zip_is_rejected(monkeypatch, tmp_path):
    import ml.model_loader as loader

    monkeypatch.setattr(loader.urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(b"not a zip"))
    monkeypatch.setattr(loader.tempfile, "gettempdir", lambda: str(tmp_path))
    with pytest.raises(ModelArtifactError, match="ZIP is invalid"):
        resolve_model_path(url="https://models.example.test/best_model.zip", expected_sha256="0" * 64)
    assert list((tmp_path / "agrivision" / "hybrid").iterdir()) == []


def test_remote_download_exceeding_size_limit_is_rejected_and_removed(monkeypatch, tmp_path):
    import ml.model_loader as loader

    monkeypatch.setattr(loader.urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(b"x" * 11))
    monkeypatch.setattr(loader.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(loader, "MAX_MODEL_BYTES", 10)
    with pytest.raises(ModelArtifactError, match="512 MB safety limit"):
        resolve_model_path(url="https://models.example.test/best_model.zip", expected_sha256="0" * 64)
    assert list((tmp_path / "agrivision" / "hybrid").iterdir()) == []


def test_remote_zip_model_can_be_loaded_and_used_for_inference(monkeypatch, tmp_path):
    import ml.model_loader as loader

    serialized_model = tmp_path / "source.joblib"
    joblib.dump(
        {
            "pipeline": FakePipeline(),
            "class_names": ["Apple___healthy", "Apple___Apple_scab"],
            "model_name": "Test classifier",
            "feature_dim": FEATURE_DIM,
        },
        serialized_model,
    )
    model_bytes = serialized_model.read_bytes()
    archive_bytes = _zip_model(model_bytes)
    digest = hashlib.sha256(model_bytes).hexdigest()
    monkeypatch.setattr(loader.urllib.request, "urlopen", lambda *_args, **_kwargs: io.BytesIO(archive_bytes))

    model_path = resolve_model_path(
        url="https://models.example.test/best_model.zip",
        expected_sha256=digest,
    )
    try:
        artifact = load_model_artifact(model_path)
        prediction = HybridPredictor(artifact, FixedExtractor()).predict(Image.new("RGB", (4, 4)))
        assert prediction.predicted_label == "Apple___Apple_scab"
    finally:
        model_path.unlink(missing_ok=True)


def test_invalid_classifier_scores_are_rejected():
    artifact = {
        "pipeline": InvalidScorePipeline(),
        "class_names": ["Apple___healthy", "Apple___Apple_scab"],
        "feature_dim": FEATURE_DIM,
    }
    with pytest.raises(ValueError, match="invalid predict_proba"):
        HybridPredictor(artifact, FixedExtractor()).predict(Image.new("RGB", (4, 4)))


def test_invalid_and_corrupted_images_are_rejected():
    for payload in (b"", b"this is not an image", b"\x89PNG\r\n\x1a\ntruncated"):
        with pytest.raises(ImageValidationError):
            validate_image_bytes(payload)


def test_oversized_upload_is_rejected_before_decoding():
    with pytest.raises(ImageValidationError, match="larger than"):
        validate_image_bytes(b"0" * (10 * 1024 * 1024 + 1))


def test_upload_returns_raw_rgb_for_model_and_exif_oriented_preview():
    payload = png_bytes()
    checked = validate_image_bytes(payload)
    assert checked.image_format == "PNG"
    assert checked.original_rgb.mode == "RGB"
    assert checked.preview_rgb.mode == "RGB"
    assert checked.size_bytes == len(payload)


@pytest.mark.skipif(not os.getenv("AGRIVISION_TEST_MODEL_PATH"), reason="No trusted trained hybrid artifact was supplied")
def test_actual_trusted_artifact_inference_when_available():
    """Optional real-model smoke test; configure only with a reviewed artifact."""
    from services.prediction_service import PredictionService

    service = PredictionService.from_artifact(os.environ["AGRIVISION_TEST_MODEL_PATH"])
    result = service.predict(validate_image_bytes(png_bytes()))
    assert result.predicted_label
    assert result.crop
