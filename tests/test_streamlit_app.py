import io
import os
from pathlib import Path
import sys

from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app.py"

pytestmark = pytest.mark.skipif(
    os.name == "nt" and os.getenv("AGRIVISION_RUN_APPTEST") != "1",
    reason="Opt in on Windows with AGRIVISION_RUN_APPTEST=1; Codex sandbox blocks Streamlit's asyncio self-pipe.",
)


def test_home_navigation_and_missing_hybrid_model_message():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert any("AgriVision AI" in item.value for item in app.title)
    assert any("Choose an image to begin" in item.value for item in app.info)

    app.radio[0].set_value("About & limitations").run()
    assert not app.exception
    assert any("About this project" in item.value for item in app.header)
    assert any("Hybrid classifier and ResNet50 feature extractor are ready" in item.value for item in app.success)


def test_valid_upload_shows_preview_and_runs_hybrid_prediction():
    image_bytes = io.BytesIO()
    Image.new("RGB", (24, 18), (80, 140, 35)).save(image_bytes, format="PNG")
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    app.file_uploader[0].upload("leaf.png", image_bytes.getvalue(), "image/png").run()
    assert any(button.label == "Analyze leaf" for button in app.button)
    app.button[0].click().run()
    assert not app.exception
    assert len(app.image) >= 1
    assert any("Predicted trained category" == item.label for item in app.metric)
    assert any("PlantVillage-trained models require additional field validation" in item.value for item in app.warning)
    assert any("Download screening report (PDF)" == item.label for item in app.get("download_button"))


def test_performance_dashboard_uses_saved_evaluation_record():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    app.radio[0].set_value("Model performance").run()
    assert not app.exception
    assert any("Model performance" in item.value for item in app.header)
    assert any(item.label == "Held-out test accuracy" for item in app.metric)
