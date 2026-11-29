# Machine-learning backend

The hybrid runtime is implemented by `preprocessing.py`, `feature_extractor.py`, `model_loader.py`, and `hybrid_predictor.py`. It creates a 2,100-value feature vector (2,048 ResNet50 values then 52 handcrafted colour values), validates the fitted classifier artifact and class mapping, and returns a structured prediction.

No trained hybrid artifact is included. The legacy MobileNetV3 training notebook and `.pth` loader remain separate and are not interchangeable with this hybrid joblib model. Only use a trusted, reviewed joblib artifact; joblib deserialization is pickle-based. For remote acquisition, configure the hybrid model HTTPS URL and SHA-256 in deployment secrets.
