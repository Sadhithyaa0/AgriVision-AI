"""Prediction adapter for trusted hybrid classifier artifacts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from ml.feature_extractor import FEATURE_DIM, FeatureExtractor


@dataclass(frozen=True)
class RankedLabel:
    label: str
    model_score: float | None


@dataclass(frozen=True)
class HybridPrediction:
    predicted_label: str
    crop: str
    condition: str
    plant_status: str
    model_name: str
    model_score: float | None
    score_semantics: str
    alternatives: tuple[RankedLabel, ...]


class HybridPredictor:
    """Run the fitted pipeline on the reference 2,100-feature vector."""

    def __init__(self, artifact: dict, feature_extractor: FeatureExtractor):
        self.pipeline = artifact["pipeline"]
        self.class_names = list(artifact["class_names"])
        self.model_name = str(artifact.get("model_name") or "Classical ML pipeline")
        self.feature_extractor = feature_extractor

    def predict(self, image: Image.Image) -> HybridPrediction:
        features = self.feature_extractor.extract(image)
        if features.shape != (FEATURE_DIM,):
            raise ValueError(f"Feature extractor returned {features.shape}; expected ({FEATURE_DIM},).")
        matrix = features.reshape(1, FEATURE_DIM)
        predicted_raw = np.asarray(self.pipeline.predict(matrix)).reshape(-1)
        if predicted_raw.size != 1:
            raise ValueError("The classifier did not return exactly one predicted class.")
        predicted_value = predicted_raw[0]
        if isinstance(predicted_value, (bool, np.bool_)) or not isinstance(
            predicted_value, (int, np.integer)
        ):
            raise ValueError("The classifier prediction is not an integer class index.")
        try:
            predicted_index = int(predicted_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("The classifier prediction is not an integer class index.") from exc
        if predicted_index < 0 or predicted_index >= len(self.class_names):
            raise ValueError("The predicted class index is outside the artifact class mapping.")

        score_by_index: dict[int, float] = {}
        if callable(getattr(self.pipeline, "predict_proba", None)):
            probabilities = np.asarray(self.pipeline.predict_proba(matrix), dtype=np.float64)
            if probabilities.shape != (1, len(self.class_names)):
                raise ValueError("The classifier score dimensions do not match the class mapping.")
            classes = getattr(self.pipeline, "classes_", np.arange(len(self.class_names)))
            class_indexes = [int(value) for value in classes]
            if len(class_indexes) != len(self.class_names) or set(class_indexes) != set(range(len(self.class_names))):
                raise ValueError("The classifier score columns do not match class_names indexes.")
            if not np.isfinite(probabilities).all():
                raise ValueError("The classifier returned non-finite scores.")
            if (probabilities < 0).any() or (probabilities > 1).any() or not np.isclose(
                probabilities[0].sum(), 1.0, atol=1e-4
            ):
                raise ValueError("The classifier returned invalid predict_proba values.")
            for column, class_index in enumerate(class_indexes):
                score_by_index[class_index] = float(probabilities[0, column])

        ranked_indexes = sorted(
            range(len(self.class_names)),
            key=lambda index: score_by_index.get(index, float("-inf")),
            reverse=True,
        ) if score_by_index else [predicted_index]
        if ranked_indexes and ranked_indexes[0] != predicted_index and score_by_index:
            raise ValueError("Classifier prediction and highest reported score disagree.")

        raw_label = self.class_names[predicted_index]
        crop, separator, raw_condition = raw_label.partition("___")
        condition = raw_condition if separator else raw_label
        plant_status = "healthy" if condition.lower() == "healthy" else "diseased_or_unknown"
        alternatives = tuple(
            RankedLabel(self.class_names[index], score_by_index.get(index))
            for index in ranked_indexes[:3]
        )
        score = score_by_index.get(predicted_index)
        return HybridPrediction(
            predicted_label=raw_label,
            crop=crop.replace("_", " "),
            condition=condition.replace("_", " "),
            plant_status=plant_status,
            model_name=self.model_name,
            model_score=score,
            score_semantics="Uncalibrated classifier score; not a field-diagnosis probability."
            if score is not None
            else "This classifier does not expose per-class scores.",
            alternatives=alternatives,
        )
