# Application services

`image_validation.py` validates upload size, format, integrity, and pixel dimensions. It returns the original RGB pixels for model inference and an EXIF-oriented RGB preview for the UI.

`prediction_service.py` isolates Streamlit from model loading and prediction. The hybrid service uses `AGRIVISION_HYBRID_MODEL_URL` and `AGRIVISION_HYBRID_MODEL_SHA256` for remote artifact acquisition. Remote downloads require HTTPS and a SHA-256 digest and are stored only in temporary storage. `joblib` artifacts must still come from a trusted, reviewed source. The legacy MobileNet loader continues to use `AGRIVISION_MODEL_URL` and `AGRIVISION_MODEL_SHA256`.
