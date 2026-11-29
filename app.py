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
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms

from core.disease_info import describe_label, format_label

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


def render_sidebar() -> str:
    st.sidebar.title("AgriVision AI")
    st.sidebar.caption("Crop health screening · MobileNetV3")
    page = st.sidebar.radio("Navigate", ["Leaf analysis", "About & limitations"], label_visibility="collapsed")
    st.sidebar.divider()
    st.sidebar.caption("Educational decision support. Confirm uncertain findings with a local agricultural expert.")
    return page


def main() -> None:
    st.set_page_config(page_title="AgriVision AI", page_icon="🌱", layout="wide")
    page = render_sidebar()
    st.title("🌱 AgriVision AI")
    st.caption("An image-based crop disease screening prototype")

    if page == "About & limitations":
        st.header("About this project")
        st.write("AgriVision AI uses a fine-tuned MobileNetV3-Small image classifier to rank leaf categories represented in its training data.")
        st.warning("PlantVillage-trained models require additional field validation before agricultural deployment. Lab-style images do not represent all real growing conditions.")
        st.write("The classifier cannot confirm a diagnosis, detect diseases outside its training labels, or recommend pesticide use. Use the result as a screening prompt and consult a qualified local extension professional.")
        st.subheader("Model status")
        try:
            path = _checkpoint_path()
            if path is None:
                st.info("No trained checkpoint is configured. See README.md for the Colab training and model setup steps.")
            else:
                model, classes = load_model(str(path), _sha256(path))
                del model
                st.success(f"Verified checkpoint loaded with {len(classes)} classes.")
        except Exception as exc:
            st.error(f"Model setup needs attention: {exc}")
        return

    st.header("Check a leaf image")
    st.write("Upload a clear, well-lit image showing one crop leaf. The model returns its most likely trained labels.")
    upload = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png", "webp"], help=f"Maximum size: {MAX_UPLOAD_MB} MB")
    if upload is None:
        st.info("Choose an image to begin.")
        return
    if upload.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"The image is larger than {MAX_UPLOAD_MB} MB. Resize it and try again.")
        return
    try:
        image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        st.error("This file could not be read as an image. Try a valid JPG, PNG, or WebP file.")
        return

    left, right = st.columns([1, 1.2], gap="large")
    with left:
        st.image(image, caption="Uploaded image", use_container_width=True)
    with right:
        st.subheader("Screening result")
        try:
            checkpoint = _checkpoint_path()
            if checkpoint is None:
                st.error("A trained model checkpoint is not configured, so no prediction was made.")
                st.caption("Follow README.md to train a checkpoint in Google Colab, then add its verified model URL and SHA-256 to Streamlit secrets.")
                return
            model, classes = load_model(str(checkpoint), _sha256(checkpoint))
            with torch.inference_mode():
                scores = torch.softmax(model(PREPROCESS(image).unsqueeze(0))[0], dim=0)
            top = torch.topk(scores, min(3, len(classes)))
            for rank, (index, score) in enumerate(zip(top.indices.tolist(), top.values.tolist()), start=1):
                label = classes[index]
                if rank == 1:
                    st.metric("Most likely trained category", format_label(label), f"{score:.1%} model score")
                    st.caption("The score is a model confidence value, not the probability that a field diagnosis is correct.")
                    for item in describe_label(label):
                        st.write(item)
                else:
                    st.write(f"{rank}. {format_label(label)} · {score:.1%}")
            st.warning("PlantVillage-trained models require additional field validation before agricultural deployment. A photo classifier can be wrong, especially on field images or conditions absent from training.")
        except Exception as exc:
            st.error(f"The model could not run. Check the checkpoint URL, SHA-256, and model format. Details: {exc}")


if __name__ == "__main__":
    main()
