# AgriVision AI technical audit

**Audit date:** 2026-11-29
**Scope:** canonical Streamlit checkout, hybrid inference path, available saved metrics, and the preserved MobileNetV3 notebook path.

## Architecture reviewed

- `app.py` is the Streamlit entry point. It selects the page/backend, accepts images, loads the selected model, and renders results.
- `services/image_validation.py` checks image bytes, format, upload size, pixel count, and display orientation.
- `services/prediction_service.py` is the Streamlit-to-hybrid boundary.
- `ml/preprocessing.py`, `ml/feature_extractor.py`, `ml/model_loader.py`, and `ml/hybrid_predictor.py` implement the 2,100-feature ResNet50 + handcrafted colour + scikit-learn pipeline.
- `core/disease_info.py` maps trained labels to cautious descriptions and general inspection guidance.
- `models/best_model.joblib` is available in this local checkout but ignored by Git. `models/best_model.manifest.json` records its expected SHA-256 and provenance. `results/metrics.json` contains the supplied benchmark results.
- `notebooks/AgriVision_AI_Training.ipynb` is a separate MobileNetV3-Small training path. It does not create the hybrid joblib artifact.
- The remaining `assets`, `config`, `database`, `knowledge`, `ui`, and `services` directories contain configuration or documentation; no SQLite persistence layer or user-image store is present.

## Findings and disposition

### Critical

No critical code defect was established in the inspected runtime path. The default hybrid backend remains the ResNet50 feature extractor plus the fitted Logistic Regression pipeline; no model replacement or retraining was performed.

### High

| Finding | Evidence / impact | Disposition |
|---|---|---|
| Uploads had no explicit analysis action and the prediction/result view was visually unstructured. | The prior Streamlit flow ran directly after upload and had no staged preview-to-analysis interaction. | Added preview-first workflow, explicit Analyze button, processing indicator, result status, score semantics, and report action. |
| Unhandled inference details were displayed to users. | A broad exception message included exception text, which can expose implementation paths or artifact details. | User-facing output is now generic; diagnostic details are logged server-side. |
| Model comparison metrics existed but had no in-app view. | `results/metrics.json` contains recorded CV comparisons and held-out metrics. | Added a dashboard that reads the saved JSON and separates CV from held-out results. Missing or malformed metrics are not synthesized. |

### Medium

| Finding | Evidence / impact | Disposition |
|---|---|---|
| The hybrid training source and PlantVillage data are not included. | The manifest records source hashes/revision and `metrics.json` reports the training protocol, but the corresponding hybrid training source and dataset are absent from this checkout. | Documented as an audit boundary. Data leakage, split implementation, and independent reproduction of the reported values cannot be verified from this repository alone. No retraining was attempted. |
| The model is closed-set and scores are not calibrated. | The predictor validates class mapping and optional score dimensions, but there is no verified out-of-distribution rejection or calibration process. | UI, PDF, README, and warnings identify scores as uncalibrated and results as screening-only. |
| Session history was not available. | The app previously retained no prior result in the current browser session. | Added a small session-only label/time history; images are not persisted. It is cleared when the session ends. |
| No downloadable screening report was available. | The interface displayed results only. | Added a dependency-free, one-page PDF report generator and a validity test for its PDF cross-reference. |
| Pytest discovery could recurse into the ignored `work/` validation environment. | Root-level `pytest` discovered third-party package test suites inside the temporary Python environment. | Added `pytest.ini` to restrict discovery to `tests/` and exclude temporary/environment directories. |

### Low

| Finding | Evidence / impact | Disposition |
|---|---|---|
| Presentation logic was concentrated in the entry point. | `app.py` mixed model orchestration and all page presentation. | Added `ui/theme.py` and `ui/dashboard.py`; kept the root entry point and inference service boundary. |
| Responsive visual styling and deployment theme were not configured. | No `.streamlit/config.toml` or shared visual system was present. | Added a forest/sage/ivory theme, compact responsive rules, reduced-motion handling, and Streamlit theme settings. |

## Model and feature contract

The implementation is consistent with the manifest contract: 2,048 ResNet50 ImageNet1K V1 embedding values followed by 24 normalized RGB histogram bins, 24 normalized HSV histogram bins, and four colour ratios (green, yellow, brown, dark). The ResNet input is warped to 224 × 224 and normalized with ImageNet mean/std. Handcrafted colour features use the original-size RGB image, with OpenCV RGB-to-BGR then BGR-to-HSV conventions. The model loader checks the 2,100 input width and ordered integer-to-class mapping before prediction.

The local artifact SHA-256 is expected to match `93f4aa2618e9223e140618225522fb2c07337bdb423b560d6a48215e81f24f43`. A checksum verifies bytes against a recorded digest; trust still depends on artifact provenance review because joblib uses pickle serialization.

## Evaluation record and limitations

The checked-in `results/metrics.json` records four candidate classifiers, five-fold stratified cross-validation, a stratified 85:15 held-out split, 5,700 samples, and 38 labels. The selected Logistic Regression record reports mean CV accuracy 94.59%, held-out accuracy 95.20%, and held-out macro F1 95.20%. The new dashboard labels CV and held-out values separately. These are supplied PlantVillage benchmark values, not field-performance claims. The data and hybrid training source were not available to independently recompute them or check for group/source leakage.

PlantVillage-trained models require additional field validation before agricultural deployment. No independent field validation, calibrated diagnostic probability, or verified out-of-distribution rejection is established here. The disease guidance is intentionally general and must not be treated as treatment advice.

## Validation scope

Validation was performed in a clean Python 3.11.18 environment with the trusted model and cached ResNet weights available. The complete suite passed: **19 passed**. The `AGRIVISION_RUN_APPTEST=1` opt-in enabled all three Streamlit UI tests. `pip check` reported no broken requirements. The application started locally; Streamlit's health endpoint and home page returned HTTP 200. The real inference validation script loaded the model and returned predictions for four supplied leaf photographs; these outputs were not treated as ground-truth evaluations. The local browser preview could not connect through the Codex browser sandbox, so responsive rendering was not visually inspected there. Community Cloud deployment and independent field validation remain unverified.
