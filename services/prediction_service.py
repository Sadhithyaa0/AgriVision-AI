"""Thin application service separating Streamlit from the ML backend."""

from __future__ import annotations

from pathlib import Path

from ml.feature_extractor import FeatureExtractor
from ml.hybrid_predictor import HybridPrediction, HybridPredictor
from ml.model_loader import load_model_artifact
from services.image_validation import ValidatedImage, validate_image_bytes


class PredictionService:
    def __init__(self, predictor: HybridPredictor):
        self.predictor = predictor

    @classmethod
    def from_artifact(cls, artifact_path: str | Path) -> "PredictionService":
        artifact = load_model_artifact(artifact_path)
        return cls.from_loaded_artifact(artifact)

    @classmethod
    def from_loaded_artifact(cls, artifact: dict) -> "PredictionService":
        """Build the service from an already validated artifact dictionary."""
        extractor = FeatureExtractor(device="cpu")
        return cls(HybridPredictor(artifact, extractor))

    def validate_upload(self, data: bytes) -> ValidatedImage:
        return validate_image_bytes(data)

    def predict(self, image: ValidatedImage) -> HybridPrediction:
        return self.predictor.predict(image.original_rgb)
