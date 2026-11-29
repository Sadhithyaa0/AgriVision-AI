# Model workflow

The Google Colab notebook in `notebooks/AgriVision_AI_Training.ipynb` trains MobileNetV3-Small on a user-provided PlantVillage folder. It writes a checkpoint containing the class labels and model state, plus computed evaluation artifacts. No trained checkpoint is included in this repository. A checkpoint URL and its SHA-256 can be configured in Streamlit secrets; the app checks the checksum before loading weights.
