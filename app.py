"""AgriVision AI Streamlit application."""

from __future__ import annotations

import hashlib
import os
import tempfile
from urllib.parse import urlparse
import urllib.request
from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from torchvision import models, transforms

from core.disease_info import describe_label, format_label, guidance_for_label
from ml.model_loader import resolve_model_path, sha256_file
from services.image_validation import ImageValidationError, validate_image_bytes
from services.prediction_service import PredictionService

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
    st.sidebar.title("AgriVision AI")
    st.sidebar.caption("Crop health screening · hybrid image analysis")
    page = st.sidebar.radio("Navigate", ["Leaf analysis", "About & limitations"], label_visibility="collapsed")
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
        st.error(f"Model setup needs attention: {exc}")


def main() -> None:
    st.set_page_config(page_title="AgriVision AI", page_icon="🌱", layout="wide")
    page, backend = render_sidebar()
    st.title("🌱 AgriVision AI")
    st.caption("An image-based crop disease screening prototype")

    if page == "About & limitations":
        st.header("About this project")
        st.write("AgriVision AI can use a hybrid ResNet50 image embedding with handcrafted colour features and a fitted classical classifier. The existing MobileNetV3-Small implementation remains available as a legacy backend.")
        st.warning("PlantVillage-trained models require additional field validation before agricultural deployment. Lab-style images do not represent all real growing conditions.")
        st.write("The classifier cannot confirm a diagnosis, detect diseases outside its training labels, or recommend pesticide use. Use the result as a screening prompt and consult a qualified local extension professional.")
        st.caption("Hybrid scores are uncalibrated classifier outputs when the supplied model exposes them; they are not diagnosis probabilities.")
        _render_model_status(backend)
        return

    st.header("Check a leaf image")
    st.write("Upload a clear, well-lit image showing one crop leaf. The selected model can only rank labels represented in its training data.")
    upload = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png", "webp"], help=f"Maximum size: {MAX_UPLOAD_MB} MB")
    if upload is None:
        st.info("Choose an image to begin.")
        return
    try:
        validated_image = validate_image_bytes(upload.getvalue())
    except ImageValidationError as exc:
        st.error(str(exc))
        return

    left, right = st.columns([1, 1.2], gap="large")
    with left:
        st.image(validated_image.preview_rgb, caption="Uploaded image", width="stretch")
    with right:
        st.subheader("Screening result")
        try:
            if backend == "Hybrid ResNet50 + Classical ML":
                artifact = resolve_model_path(
                    url=_streamlit_setting("AGRIVISION_HYBRID_MODEL_URL"),
                    expected_sha256=_streamlit_setting("AGRIVISION_HYBRID_MODEL_SHA256"),
                )
                if artifact is None:
                    st.error("A trained hybrid classifier is not configured, so no prediction was made.")
                    st.caption("See README.md for trusted artifact acquisition and SHA-256 setup. The model is not included in this repository.")
                    return
                service = load_hybrid_service(str(artifact), sha256_file(artifact))
                prediction = service.predict(validated_image)
                label = prediction.predicted_label
                st.metric("Predicted trained category", format_label(label))
                st.caption(f"Crop: {prediction.crop} · Condition: {prediction.condition} · Model: {prediction.model_name}")
                if prediction.model_score is not None:
                    st.metric("Model score (uncalibrated)", f"{prediction.model_score:.1%}")
                st.caption(prediction.score_semantics)
                for item in describe_label(label):
                    st.write(item)
                guidance = guidance_for_label(label)
                with st.expander("Symptoms to inspect and general prevention"):
                    st.markdown(f"**Symptoms to inspect:** {guidance['Symptoms to inspect']}")
                    st.markdown(f"**General prevention:** {guidance['General prevention']}")
                if len(prediction.alternatives) > 1:
                    st.markdown("**Other ranked training labels**")
                    for rank, alternative in enumerate(prediction.alternatives[1:], start=2):
                        score_text = f" · {alternative.model_score:.1%} uncalibrated score" if alternative.model_score is not None else ""
                        st.write(f"{rank}. {format_label(alternative.label)}{score_text}")
            else:
                checkpoint = _checkpoint_path()
                if checkpoint is None:
                    st.error("A MobileNetV3 checkpoint is not configured, so no prediction was made.")
                    st.caption("The existing notebook creates this checkpoint. It is separate from the hybrid model artifact.")
                    return
                model, classes = load_model(str(checkpoint), _sha256(checkpoint))
                with torch.inference_mode():
                    scores = torch.softmax(model(PREPROCESS(validated_image.preview_rgb).unsqueeze(0))[0], dim=0)
                top = torch.topk(scores, min(3, len(classes)))
                for rank, (index, score) in enumerate(zip(top.indices.tolist(), top.values.tolist()), start=1):
                    label = classes[index]
                    if rank == 1:
                        st.metric("Most likely trained category", format_label(label), f"{score:.1%} model score")
                        st.caption("The score is a model confidence value, not the probability that a field diagnosis is correct.")
                        for item in describe_label(label):
                            st.write(item)
                        guidance = guidance_for_label(label)
                        with st.expander("Symptoms to inspect and general prevention"):
                            st.markdown(f"**Symptoms to inspect:** {guidance['Symptoms to inspect']}")
                            st.markdown(f"**General prevention:** {guidance['General prevention']}")
                    else:
                        st.write(f"{rank}. {format_label(label)} · {score:.1%}")
            st.warning("PlantVillage-trained models require additional field validation before agricultural deployment. A photo classifier can be wrong, especially on field images or conditions absent from training.")
        except Exception as exc:
            st.error(f"The model could not run. Check the selected model source, SHA-256, and artifact format. Details: {exc}")


if __name__ == "__main__":
    main()
