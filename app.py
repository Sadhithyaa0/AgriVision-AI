"""AgriVision AI Streamlit application."""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from datetime import datetime, timezone
from types import SimpleNamespace
from urllib.parse import urlparse
import urllib.request
from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from torchvision import models, transforms

from core.disease_info import describe_label, format_label, guidance_for_label
from ml.model_loader import resolve_model_path, sha256_file
from ml.hybrid_predictor import RankedLabel
from services.reporting import create_screening_pdf
from services.image_validation import ImageValidationError, validate_image_bytes
from services.prediction_service import PredictionService
from ui.dashboard import load_metrics, render_performance_dashboard
from ui.theme import apply_theme, render_hero, render_kpi, render_sidebar_brand

APP_ROOT = Path(__file__).resolve().parent
LOCAL_CHECKPOINT = APP_ROOT / "models" / "mobilenetv3_plantvillage.pth"
IMAGE_SIZE = 224
MAX_UPLOAD_MB = 10
PREPROCESS = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)
LOGGER = logging.getLogger("agrivision")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_path() -> Path | None:
    """Resolve a local checkpoint or fetch a configured, checksum-pinned URL."""
    url = os.getenv("AGRIVISION_MODEL_URL", "").strip()
    expected = os.getenv("AGRIVISION_MODEL_SHA256", "").strip().lower()
    if not url:
        return LOCAL_CHECKPOINT if LOCAL_CHECKPOINT.is_file() else None
    if urlparse(url).scheme != "https":
        raise ValueError("AGRIVISION_MODEL_URL must use HTTPS.")
    if not expected or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("AGRIVISION_MODEL_SHA256 must be a 64-character hexadecimal SHA-256 checksum.")
    cache = Path(tempfile.gettempdir()) / "agrivision_mobilenetv3.pth"
    if not cache.is_file() or _sha256(cache) != expected:
        request = urllib.request.Request(url, headers={"User-Agent": "AgriVision-AI/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response, cache.open("wb") as out:
            total = 0
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > 300 * 1024 * 1024:
                    raise ValueError("The model download exceeds the 300 MB safety limit.")
                out.write(chunk)
        if _sha256(cache) != expected:
            cache.unlink(missing_ok=True)
            raise ValueError("The downloaded model SHA-256 does not match the configured checksum.")
    return cache


@st.cache_resource(show_spinner="Loading the verified MobileNetV3 model…")
def load_model(checkpoint_path: str, file_hash: str):
    """Load only a state-dict checkpoint after the caller has verified its hash."""
    del file_hash  # Included in the cache key so changed files trigger a reload.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("classes"), list):
        raise ValueError("Checkpoint format is invalid; expected the AgriVision training notebook format.")
    classes = checkpoint["classes"]
    if not classes or not all(isinstance(label, str) for label in classes):
        raise ValueError("Checkpoint class labels are missing or invalid.")
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, len(classes))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, classes


@st.cache_resource(show_spinner="Loading the verified hybrid ResNet50 + ML model…")
def load_hybrid_service(artifact_path: str, artifact_hash: str):
    """Cache the fitted pipeline and pretrained feature extractor by digest."""
    del artifact_hash  # Cache key invalidates the service when the file changes.
    return PredictionService.from_artifact(artifact_path)


def _streamlit_setting(key: str) -> str:
    value = os.getenv(key, "").strip()
    if value:
        return value
    try:
        return str(st.secrets.get(key, "")).strip()
    except Exception:
        return ""


def render_sidebar() -> tuple[str, str]:
    render_sidebar_brand()
    st.sidebar.caption("A thoughtful first look at crop health.")
    page = st.sidebar.radio(
        "Navigate",
        ["Leaf analysis", "Model performance", "About & limitations"],
        label_visibility="collapsed",
    )
    backend = st.sidebar.selectbox(
        "Inference backend",
        ["Hybrid ResNet50 + Classical ML", "MobileNetV3 (legacy)"],
        help="The hybrid backend is selected by default. The existing MobileNetV3 path remains available.",
    )
    st.sidebar.divider()
    st.sidebar.caption("Educational decision support. Confirm uncertain findings with a local agricultural expert.")
    return page, backend


def _render_model_status(backend: str) -> None:
    st.subheader("Model status")
    try:
        if backend == "Hybrid ResNet50 + Classical ML":
            path = resolve_model_path(
                url=_streamlit_setting("AGRIVISION_HYBRID_MODEL_URL"),
                expected_sha256=_streamlit_setting("AGRIVISION_HYBRID_MODEL_SHA256"),
            )
            if path is None:
                st.info("No trained hybrid classifier is configured. No prediction will be made.")
                return
            service = load_hybrid_service(str(path), sha256_file(path))
            del service
            st.success("Hybrid classifier and ResNet50 feature extractor are ready.")
        else:
            path = _checkpoint_path()
            if path is None:
                st.info("No MobileNetV3 checkpoint is configured.")
                return
            model, classes = load_model(str(path), _sha256(path))
            del model
            st.success(f"Verified MobileNetV3 checkpoint loaded with {len(classes)} classes.")
    except Exception as exc:
        LOGGER.exception("Model status check failed (%s).", backend)
        st.error("Model setup needs attention. Review the artifact settings and application logs.")


@st.cache_data(show_spinner=False)
def _evaluation_metrics() -> dict:
    return load_metrics(APP_ROOT / "results" / "metrics.json")


def _render_overview(backend: str, metrics: dict) -> None:
    render_hero()
    best = metrics.get("best_model", {})
    classes = metrics.get("class_names", [])
    columns = st.columns(3, gap="medium")
    with columns[0]:
        render_kpi("Learned categories", str(len(classes)) if classes else "Not recorded", "Crop and condition labels")
    with columns[1]:
        held_out = best.get("held_out_test_accuracy")
        render_kpi("Held-out test accuracy", f"{held_out:.2%}" if isinstance(held_out, (int, float)) else "Not recorded", "PlantVillage split · benchmark only")
    with columns[2]:
        render_kpi("Selected classifier", str(best.get("model", "Not recorded")), "ResNet50 + colour features")

    model_path = APP_ROOT / "models" / "best_model.joblib"
    hybrid_model_url = _streamlit_setting("AGRIVISION_HYBRID_MODEL_URL")
    hybrid_model_sha256 = _streamlit_setting("AGRIVISION_HYBRID_MODEL_SHA256")
    remote_configured = bool(hybrid_model_url and hybrid_model_sha256)
    if backend == "Hybrid ResNet50 + Classical ML":
        if model_path.is_file():
            st.success("Hybrid artifact is available locally. Its schema is checked when you run an analysis.")
        elif remote_configured:
            st.info("A remote hybrid artifact source is configured. Its checksum is checked when the model is fetched.")
        else:
            st.warning("The hybrid model is unavailable. Configure both AGRIVISION_HYBRID_MODEL_URL and AGRIVISION_HYBRID_MODEL_SHA256, or provide the verified local artifact, before screening predictions can run.")
    else:
        st.info("MobileNetV3 is a preserved legacy option. Its separate checkpoint must be configured before it can make predictions.")


def _record_screening(label: str, crop: str, condition: str, image_bytes: bytes) -> None:
    """Keep minimal recent results in this browser session; never save photos."""
    import hashlib as _hashlib

    fingerprint = _hashlib.sha256(image_bytes).hexdigest()
    if st.session_state.get("last_screening_fingerprint") == fingerprint:
        return
    rows = list(st.session_state.get("screening_history", []))
    rows.insert(0, {
        "time": datetime.now(timezone.utc).strftime("%H:%M UTC"),
        "crop": crop,
        "condition": condition,
        "label": label,
    })
    st.session_state["screening_history"] = rows[:5]
    st.session_state["last_screening_fingerprint"] = fingerprint


def _render_history() -> None:
    rows = st.session_state.get("screening_history", [])
    if not rows:
        return
    with st.expander("Recent screenings in this session", expanded=False):
        st.caption("Only labels and times are kept temporarily in this browser session. Uploaded photos are not stored.")
        for item in rows:
            st.write(f"**{item['crop']}** · {item['condition']}  —  {item['time']}")


def _render_prediction(prediction, validated_image, image_bytes: bytes) -> None:
    label = prediction.predicted_label
    healthy = prediction.plant_status == "healthy"
    status_text = "Healthy training-label match" if healthy else "Potential disease pattern flagged"
    status_class = "av-healthy" if healthy else "av-caution"
    st.markdown(
        f'<div class="av-result-status {status_class}">{status_text}</div>',
        unsafe_allow_html=True,
    )
    st.metric("Predicted trained category", format_label(label))
    st.caption(f"Crop: {prediction.crop} · Condition: {prediction.condition} · Model: {prediction.model_name}")
    if prediction.model_score is not None:
        st.metric("Model score · uncalibrated", f"{prediction.model_score:.1%}")
    st.caption(prediction.score_semantics)
    st.markdown("**What this training label means**")
    for item in describe_label(label):
        st.write(item)
    guidance = guidance_for_label(label)
    with st.expander("Symptoms to inspect and general prevention", expanded=True):
        st.markdown(f"**Symptoms to inspect:** {guidance['Symptoms to inspect']}")
        st.markdown(f"**General prevention:** {guidance['General prevention']}")
    if len(prediction.alternatives) > 1:
        st.markdown("**Other ranked training labels**")
        for rank, alternative in enumerate(prediction.alternatives[1:], start=2):
            score_text = f" · {alternative.model_score:.1%} uncalibrated score" if alternative.model_score is not None else ""
            st.write(f"{rank}. {format_label(alternative.label)}{score_text}")

    report = create_screening_pdf(
        prediction=prediction,
        guidance=guidance,
        explanations=describe_label(label),
    )
    st.download_button(
        "Download screening report (PDF)",
        data=report,
        file_name="agrivision-screening-report.pdf",
        mime="application/pdf",
        help="The report contains this model result and its field-validation limitations.",
    )
    _record_screening(label, prediction.crop, prediction.condition, image_bytes)
    st.warning("PlantVillage-trained models require additional field validation before agricultural deployment. A photo classifier can be wrong, especially on field images or conditions absent from training.")


def main() -> None:
    st.set_page_config(page_title="AgriVision AI", page_icon="🌱", layout="wide")
    apply_theme()
    page, backend = render_sidebar()
    st.title("🌱 AgriVision AI")
    st.caption("Image-based crop disease screening and agricultural decision support")

    if page == "Model performance":
        try:
            render_performance_dashboard(_evaluation_metrics())
        except (OSError, ValueError, TypeError) as exc:
            LOGGER.exception("Could not render the saved model evaluation metrics.")
            st.error("The saved evaluation record could not be read, so no performance values are displayed.")
        return

    if page == "About & limitations":
        st.header("About this project")
        about_left, about_right = st.columns([1.1, 0.9], gap="large")
        with about_left, st.container(border=True):
            st.subheader("A screening prompt, not a diagnosis")
            st.write("The default hybrid model combines a ResNet50 image embedding, handcrafted colour features, and a fitted classical classifier. The preserved MobileNetV3-Small implementation remains available as a separate legacy backend.")
            st.write("A closed-set model can only rank labels it learned. It cannot confirm disease, reliably reject unfamiliar conditions, or recommend pesticide use.")
        with about_right, st.container(border=True):
            st.subheader("Use with care")
            st.write("Compare several plants, inspect both sides of leaves, and consider weather, pests, and growing conditions. Ask a qualified local extension professional before treatment decisions.")
            st.caption("Hybrid classifier scores are uncalibrated outputs, not probabilities that a field diagnosis is correct.")
        st.warning("PlantVillage-trained models require additional field validation before agricultural deployment. Lab-style images do not represent all real growing conditions.")
        st.subheader("Model status")
        _render_model_status(backend)
        return

    try:
        metrics = _evaluation_metrics()
    except (OSError, ValueError, TypeError):
        metrics = {"best_model": {}, "class_names": []}
    _render_overview(backend, metrics)
    st.header("Check a leaf image")
    st.write("Begin with one clear, well-lit leaf. The selected model can only rank categories represented in its training labels.")
    upload_column, helper_column = st.columns([1.2, 0.8], gap="large")
    with upload_column:
        with st.container(border=True):
            st.markdown('<div class="av-section-label">01 · Add a leaf photo</div>', unsafe_allow_html=True)
            upload = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png", "webp"], help=f"Maximum size: {MAX_UPLOAD_MB} MB")
            if upload is not None:
                try:
                    validated_image = validate_image_bytes(upload.getvalue())
                    st.image(validated_image.preview_rgb, caption="Preview · orientation corrected for display", width="stretch")
                except ImageValidationError as exc:
                    st.error(str(exc))
                    return
            else:
                validated_image = None
    with helper_column:
        with st.container(border=True):
            st.markdown('<div class="av-section-label">A useful image</div>', unsafe_allow_html=True)
            st.subheader("One leaf, in clear light")
            st.write("Keep the leaf in focus and include its visible edges. Avoid heavy shadows, strong filters, or several overlapping leaves.")
            st.caption("JPG, PNG, or WebP · Up to 10 MB · Processed in memory")
            st.markdown("**Workflow**")
            st.write("1. Upload and preview\n2. Run the selected model\n3. Review the label and report")
    if upload is None:
        st.info("Choose an image to begin.")
        _render_history()
        return
    image_bytes = upload.getvalue()
    if validated_image is None:
        return
    action_column, _ = st.columns([0.6, 1.4])
    with action_column:
        analyze = st.button("Analyze leaf", type="primary", use_container_width=True)
    if not analyze:
        st.info("Review the preview, then select Analyze leaf to run the trained model.")
        _render_history()
        return

    try:
        with st.spinner("Preparing the image and running the selected trained model…"):
            if backend == "Hybrid ResNet50 + Classical ML":
                hybrid_model_url = _streamlit_setting("AGRIVISION_HYBRID_MODEL_URL")
                hybrid_model_sha256 = _streamlit_setting("AGRIVISION_HYBRID_MODEL_SHA256")
                local_hybrid_model = APP_ROOT / "models" / "best_model.joblib"
                if not local_hybrid_model.is_file() and not (hybrid_model_url and hybrid_model_sha256):
                    st.error("The hybrid model is unavailable. Configure both AGRIVISION_HYBRID_MODEL_URL and AGRIVISION_HYBRID_MODEL_SHA256; no prediction was made.")
                    st.caption("See README.md for trusted artifact acquisition and SHA-256 setup.")
                    return
                artifact = resolve_model_path(
                    url=hybrid_model_url,
                    expected_sha256=hybrid_model_sha256,
                )
                if artifact is None:
                    st.error("A trained hybrid classifier is not configured, so no prediction was made.")
                    st.caption("See README.md for trusted artifact acquisition and SHA-256 setup.")
                    return
                service = load_hybrid_service(str(artifact), sha256_file(artifact))
                prediction = service.predict(validated_image)
            else:
                checkpoint = _checkpoint_path()
                if checkpoint is None:
                    st.error("A MobileNetV3 checkpoint is not configured, so no prediction was made.")
                    st.caption("The preserved training notebook creates this separate legacy checkpoint.")
                    return
                model, classes = load_model(str(checkpoint), _sha256(checkpoint))
                with torch.inference_mode():
                    scores = torch.softmax(model(PREPROCESS(validated_image.preview_rgb).unsqueeze(0))[0], dim=0)
                top = torch.topk(scores, min(3, len(classes)))
                ranked = [
                    RankedLabel(classes[index], float(score))
                    for index, score in zip(top.indices.tolist(), top.values.tolist())
                ]
                label = ranked[0].label
                crop, separator, condition = label.partition("___")
                condition = condition if separator else label
                prediction = SimpleNamespace(
                    predicted_label=label,
                    crop=crop.replace("_", " "),
                    condition=condition.replace("_", " "),
                    plant_status="healthy" if condition.lower() == "healthy" else "diseased_or_unknown",
                    model_name="MobileNetV3-Small (legacy)",
                    model_score=ranked[0].model_score,
                    score_semantics="Uncalibrated model score; not a field-diagnosis probability.",
                    alternatives=tuple(ranked),
                )
        st.subheader("Screening result")
        result_image, result_details = st.columns([0.8, 1.2], gap="large")
        with result_image:
            with st.container(border=True):
                st.image(validated_image.preview_rgb, caption="Leaf image reviewed", width="stretch")
        with result_details:
            with st.container(border=True):
                _render_prediction(prediction, validated_image, image_bytes)
    except Exception:
        LOGGER.exception("Image screening failed for the selected backend (%s).", backend)
        st.error("The screening could not be completed. Check model status and try again; diagnostic details are available in the application logs.")
    _render_history()


if __name__ == "__main__":
    main()
