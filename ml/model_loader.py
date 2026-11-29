"""Resolve and validate a trusted classical-ML model artifact."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from config.settings import (
    HYBRID_MODEL_PATH,
    HYBRID_MODEL_SHA256_ENV,
    HYBRID_MODEL_URL_ENV,
)
from ml.feature_extractor import FEATURE_DIM

DEFAULT_MODEL_PATH = HYBRID_MODEL_PATH
MODEL_URL_ENV = HYBRID_MODEL_URL_ENV
MODEL_SHA256_ENV = HYBRID_MODEL_SHA256_ENV
MAX_MODEL_BYTES = 512 * 1024 * 1024


class ModelArtifactError(RuntimeError):
    """The configured model artifact cannot safely be acquired or loaded."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_model_path(
    *,
    local_path: str | Path = DEFAULT_MODEL_PATH,
    url: str | None = None,
    expected_sha256: str | None = None,
) -> Path | None:
    """Return a local artifact or download an HTTPS artifact after hash check.

    A local artifact is treated as operator-supplied and trusted. Remote
    artifacts always require a SHA-256 digest and are installed atomically.
    """
    url = (url if url is not None else os.getenv(MODEL_URL_ENV, "")).strip()
    expected = (expected_sha256 if expected_sha256 is not None else os.getenv(MODEL_SHA256_ENV, ""))
    expected = expected.strip().lower()

    if not url:
        path = Path(local_path)
        if not path.is_file():
            return None
        if expected and (not re.fullmatch(r"[0-9a-f]{64}", expected)):
            raise ModelArtifactError("The configured model SHA-256 must contain 64 hexadecimal characters.")
        if expected and sha256_file(path) != expected:
            raise ModelArtifactError("The local model SHA-256 does not match the configured digest.")
        return path

    if not url.lower().startswith("https://"):
        raise ModelArtifactError("The hybrid model URL must use HTTPS.")
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ModelArtifactError("A valid 64-character SHA-256 is required for remote model downloads.")

    cache_dir = Path(tempfile.gettempdir()) / "agrivision" / "hybrid"
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / f"best_model-{expected}.joblib"
    if destination.is_file() and sha256_file(destination) == expected:
        return destination

    temporary: Path | None = None
    request = urllib.request.Request(url, headers={"User-Agent": "AgriVision-AI/1.0"})
    total = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix="model-", suffix=".joblib.part", dir=cache_dir, delete=False
        ) as output:
            temporary = Path(output.name)
            with urllib.request.urlopen(request, timeout=60) as response:
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_MODEL_BYTES:
                        raise ModelArtifactError("The model download exceeds the 512 MB safety limit.")
                    output.write(chunk)
        if temporary is None:  # defensive; NamedTemporaryFile always sets this
            raise ModelArtifactError("Could not create a temporary model download file.")
        if sha256_file(temporary) != expected:
            raise ModelArtifactError("The downloaded model SHA-256 does not match the configured digest.")
        temporary.replace(destination)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise ModelArtifactError(f"Could not download the configured hybrid model: {exc}") from exc
    except Exception:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise
    return destination


def load_model_artifact(path: str | Path) -> dict[str, Any]:
    """Load a trusted joblib artifact and validate its pipeline/class contract.

    joblib uses pickle serialization. Only load artifacts from a trusted,
    reviewed source; a matching digest does not establish provenance.
    """
    artifact_path = Path(path)
    if not artifact_path.is_file():
        raise ModelArtifactError(f"Model artifact does not exist: {artifact_path}")
    try:
        artifact = joblib.load(artifact_path)
    except Exception as exc:
        raise ModelArtifactError(f"Could not deserialize the model artifact: {exc}") from exc

    if not isinstance(artifact, dict):
        raise ModelArtifactError("Expected a dictionary artifact produced by the hybrid training pipeline.")
    pipeline = artifact.get("pipeline")
    class_names = artifact.get("class_names")
    if pipeline is None:
        raise ModelArtifactError("The artifact does not contain a fitted 'pipeline'.")
    if not callable(getattr(pipeline, "predict", None)):
        raise ModelArtifactError("The fitted 'pipeline' does not provide a predict method.")
    if not isinstance(class_names, (list, tuple)) or not class_names:
        raise ModelArtifactError("The artifact must contain a non-empty 'class_names' list.")
    if not all(isinstance(name, str) and name.strip() for name in class_names):
        raise ModelArtifactError("Every class name must be a non-empty string.")
    if len(set(class_names)) != len(class_names):
        raise ModelArtifactError("Class names must be unique and ordered by their training label index.")
    feature_dim = artifact.get("feature_dim")
    if not isinstance(feature_dim, (int, np.integer)) or int(feature_dim) != FEATURE_DIM:
        raise ModelArtifactError(f"Artifact feature_dim must be {FEATURE_DIM}.")

    fitted_dim = getattr(pipeline, "n_features_in_", None)
    if not isinstance(fitted_dim, (int, np.integer)):
        raise ModelArtifactError("The classifier pipeline is not fitted or does not expose n_features_in_.")
    if fitted_dim != FEATURE_DIM:
        raise ModelArtifactError(f"Fitted model expects {fitted_dim} features; expected {FEATURE_DIM}.")
    fitted_classes = getattr(pipeline, "classes_", None)
    if fitted_classes is None:
        raise ModelArtifactError("The fitted classifier does not expose its class indexes.")
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) for value in fitted_classes):
        raise ModelArtifactError("Fitted model classes must be integer indexes into class_names.")
    try:
        mapped = [int(value) for value in fitted_classes]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ModelArtifactError("Fitted model classes must be integer indexes into class_names.") from exc
    if mapped != list(range(len(class_names))):
        raise ModelArtifactError("Fitted model class indexes must match class_names order exactly.")

    artifact["class_names"] = list(class_names)
    return artifact
