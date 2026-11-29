"""Environment-variable names and default paths used by deployment."""

from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
HYBRID_MODEL_PATH = APP_ROOT / "models" / "best_model.joblib"
HYBRID_MODEL_URL_ENV = "AGRIVISION_HYBRID_MODEL_URL"
HYBRID_MODEL_SHA256_ENV = "AGRIVISION_HYBRID_MODEL_SHA256"
MOBILENET_MODEL_URL_ENV = "AGRIVISION_MODEL_URL"
MOBILENET_MODEL_SHA256_ENV = "AGRIVISION_MODEL_SHA256"
