# AgriVision AI

**AI-powered crop disease screening and agricultural decision-support prototype** using PyTorch, ResNet50, handcrafted colour features, classical machine learning, and Streamlit.

> **Field-use disclaimer:** PlantVillage-trained models require additional field validation before agricultural deployment. This application provides a screening prompt, not a diagnosis or treatment instruction. Consult a qualified local agricultural extension professional before taking crop-protection action.

## Project overview

AgriVision AI provides a Streamlit interface for inspecting a crop-leaf photo against labels represented in a trained model. The default backend combines a ResNet50 image embedding with handcrafted RGB/HSV features and a fitted scikit-learn classifier. The original MobileNetV3-Small implementation and training notebook remain available as a legacy backend. A trusted 38-class hybrid artifact is available in the canonical local checkout, but it is excluded from Git; deployments must obtain it from a reviewed HTTPS release or model host and verify its SHA-256 before loading. The repository contains no dataset.

## Problem statement

Crop symptoms can be difficult to distinguish, and access to expert advice varies. A photo classifier may help organize an initial observation, but image quality, crop variety, disease prevalence, and field conditions differ from controlled datasets. A model score cannot confirm disease or safely determine treatment.

## Proposed solution

Provide an accessible upload and screening workflow that validates an image, applies documented preprocessing, checks a trusted model artifact, and presents its trained label with cautious interpretation. The Streamlit interface separates upload and reporting from model loading and prediction so the backend can be reviewed and tested independently.

## Key features

- Streamlit app at the repository root for Community Cloud.
- Modular hybrid ResNet50 + handcrafted colour + classical ML backend.
- Preserved MobileNetV3-Small checkpoint loader and Colab training notebook.
- Reference-compatible 2,100-value feature order and image preprocessing.
- HTTPS model acquisition with required SHA-256 verification for remote artifacts.
- JPG, PNG, and WebP validation, EXIF-oriented preview, and 10 MB upload limit.
- Class mapping and feature-dimension validation before inference.
- Responsive forest-green, sage, and warm-ivory interface with a preview and explicit Analyze step.
- Plain-language label explanation, symptoms to inspect, general prevention prompts, and uncertainty warnings.
- Interactive model-performance dashboard populated only from `results/metrics.json`.
- Downloadable PDF screening report and minimal session-only recent-label history; uploaded images are not retained.
- No SQLite database or API credentials required by the local application.

## Screenshots

No application screenshot is included yet. Capture screenshots from the running application after local review; do not use mock prediction screens.

## Technology stack

Python 3.11+, Streamlit, Plotly, PyTorch, Torchvision, ResNet50, OpenCV headless, NumPy, scikit-learn, joblib, Pillow, Git, and GitHub. Optional training and notebook tools are in `requirements-training.txt`; test tools are in `requirements-dev.txt`.

## System architecture

```text
Browser upload
  -> app.py (Streamlit navigation, preview, explicit analysis action)
  -> ui/theme.py + ui/dashboard.py (visual system and saved-metrics view)
  -> services/image_validation.py (format, size, integrity and pixel checks)
  -> services/prediction_service.py (frontend/backend boundary)
  -> ml/model_loader.py (trusted artifact lookup, HTTPS + SHA-256, schema checks)
  -> ml/feature_extractor.py
       ├─ ResNet50 ImageNet embedding (2,048 values)
       └─ original RGB colour features (52 values)
  -> ml/hybrid_predictor.py (class mapping, prediction and optional scores)
  -> core/disease_info.py (label explanation and cautious visual prompts)
  -> services/reporting.py (downloadable one-page PDF report)

notebooks/AgriVision_AI_Training.ipynb -> existing MobileNetV3 legacy training path
External trusted training/release process -> models/best_model.joblib (not committed)
```

No SQLite database is used. Uploaded images are processed in memory and are not stored. Streamlit Community Cloud local storage is ephemeral and must not be relied on for persistence.

## Design-thinking methodology

1. **Empathize:** Consider growers and learners who need an accessible first look, including mobile use and limited bandwidth.
2. **Define:** A visual classifier can rank learned patterns but cannot establish a field diagnosis.
3. **Ideate:** Combine a model with clear limitations, upload validation, plain-language information, and an expert escalation path.
4. **Prototype:** Preserve the Streamlit UI and isolate the inference backend behind a service layer.
5. **Test:** Check preprocessing, artifact integrity, class mappings, image errors, and held-out model performance. Field validation with local crop specialists remains necessary.

## Dataset information

The reference classifier is described as trained on PlantVillage-style class folders. This project does not contain or redistribute PlantVillage images. The existing MobileNet notebook also expects a class-folder dataset and reports its own evaluation only after a training run. Document the exact dataset source, version, class list, sampling, split method, and provenance alongside any model artifact.

## Dataset attribution and licensing

PlantVillage dataset files and mirrors may have different or unclear terms. The upstream `spMohanty/PlantVillage-Dataset` repository requests citation but does not provide a clear dataset license file; the Hugging Face `mohanty/PlantVillage` dataset card states CC BY-SA 3.0. Verify the applicable terms for the exact copy used before training or redistribution, preserve required attribution, and follow any ShareAlike terms. Do not assume the paper's license automatically licenses its image dataset.

If using PlantVillage, cite S. P. Mohanty, D. P. Hughes, and M. Salathé, “Using Deep Learning for Image-Based Plant Disease Detection,” *Frontiers in Plant Science*, 7:1419 (2016), [doi:10.3389/fpls.2016.01419](https://doi.org/10.3389/fpls.2016.01419). Sources: [upstream dataset repository](https://github.com/spMohanty/PlantVillage-Dataset) and [Hugging Face dataset card](https://huggingface.co/datasets/mohanty/PlantVillage).

## Machine learning methodology

The hybrid contract independently implemented here follows the reference repository's documented feature interface; reference source files have not been copied. A pretrained Torchvision ResNet50 with its classification head replaced by identity produces a 2,048-value embedding. The extractor appends, in order: 24 normalized RGB histogram bins (8 per channel), 24 normalized HSV histogram bins (8 per channel), and four ratios (green, yellow, brown, dark), for 2,100 float32 values. RGB/HSV statistics use the original-sized RGB pixels. For ResNet, the RGB image is resized directly to 224×224 and normalized with ImageNet mean/std.

The supplied training pipeline fits a `StandardScaler` + `LogisticRegression` scikit-learn pipeline over these vectors. The verified artifact contains `pipeline`, ordered `class_names` (integer index `i` maps to `class_names[i]`), and `feature_dim: 2100`; the loader validates all three. There are 38 classes. It does not silently substitute a different model or invent outputs.

## Hybrid artifact contract

Put the local artifact at exactly `models/best_model.joblib`. This binary is ignored by Git. The loader requires the serialized object to be a dictionary with:

| Key | Required value |
|---|---|
| `pipeline` | Fitted scikit-learn-compatible estimator/pipeline exposing `predict`, `n_features_in_ == 2100`, and `classes_ == [0, 1, …, C-1]` in that order. The pipeline must have been fitted on the hybrid features above. |
| `class_names` | A non-empty list of unique, non-empty strings. Index `i` is the exact label for model class `i`; order must match training labels and the pipeline’s `classes_`. PlantVillage labels commonly look like `Apple___Apple_scab` or `Apple___healthy`. |
| `feature_dim` | Integer `2100`. Both the artifact field and fitted pipeline input dimension are checked. |

Optional `model_name` is shown in the report. Reference-pipeline artifacts may also contain `test_acc` and `test_f1`; the application does not treat those as independently verified or display them as project performance claims. `predict_proba` is optional; if supplied, dimensions and score values are checked. Scores are labelled uncalibrated.

For a reproducible and reviewable release, package a small companion `best_model.manifest.json` next to the binary (or in its release metadata) with these fields populated from the actual training run: artifact filename and SHA-256; feature-contract identifier/version; exact ordered `class_names`; ResNet weight enum; dataset source, version, terms/license, and attribution; training-code repository and commit; split method/seed and per-class/sample counts; Python, Torch, Torchvision, OpenCV, NumPy, scikit-learn, and joblib versions; and actual held-out evaluation protocol/results. Do not fill in unknown values or copy metrics from a different model run. The app currently enforces the embedded joblib contract and remote-file digest; the sidecar is for provenance/reproducibility and is not currently parsed by the runtime loader.

The class mapping is an index mapping, not a classifier label string mapping: `pipeline.predict(X)[0] == 0` means `class_names[0]`. For score columns, the loader requires `pipeline.classes_` to be the sequential indexes; output column `j` corresponds to class index `classes_[j]`.

The ResNet ImageNet weights use Torchvision's official `ResNet50_Weights.IMAGENET1K_V1` enum. Torchvision downloads/verifies these weights when they are not cached. Training and inference must use this same backbone weight version and the same feature ordering/preprocessing.

## Model evaluation metrics

The **Model performance** page reads the supplied `results/metrics.json` record. It displays five-fold cross-validation comparisons separately from the selected Logistic Regression model's held-out PlantVillage results. The record reports mean CV accuracy 94.59%, mean CV macro F1 94.56%, held-out test accuracy 95.20%, and held-out macro F1 95.20%. These figures describe the recorded PlantVillage subset and split only; they are not field-performance claims. The hybrid training source and dataset are not included in this repository, so the reported values and training pipeline are not independently reproduced here. The legacy notebook's metrics, when generated, belong to its separate MobileNetV3 model.

## Installation instructions

Install Python 3.11 or newer and Git. Create and activate a virtual environment.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For local test execution install `requirements-dev.txt`. Notebook and training tools are optional and install from `requirements-training.txt`. Runtime requirements keep the CPU PyTorch/Torchvision pair pinned together, use NumPy compatible with Python 3.11, and use headless OpenCV for cloud deployment. Plotly provides interactive charts; PDF creation uses the Python standard library.

## Local execution instructions

From the repository root:

```bash
streamlit run app.py
```

The overview, saved-metrics dashboard, and navigation work without a model artifact. On **Leaf analysis**, upload a JPG, PNG, or WebP image and select **Analyze leaf** to run the selected backend. If the hybrid model is not configured, the app clearly reports that no prediction was made. The **MobileNetV3 (legacy)** option remains available for a compatible checkpoint from the existing notebook. A result can be downloaded as a one-page PDF. Recent labels are retained only for the current browser session; image files are not stored.

## Model checkpoint acquisition

The friend’s public reference repository does not contain a trained `best_model.joblib` checkpoint. Obtain a model artifact from a trusted training run and verify its provenance before use. The hybrid loader expects a scikit-learn `joblib` dictionary containing:

- `pipeline`: fitted classifier/scaler pipeline.
- `class_names`: unique ordered class-name strings, where integer label `i` corresponds to `class_names[i]`.
- `feature_dim`: integer `2100`.
- Optional `model_name` for display.

The verified artifact is `models/best_model.joblib` with SHA-256 `93f4aa2618e9223e140618225522fb2c07337bdb423b560d6a48215e81f24f43`. Its manifest and training metrics are recorded in `models/best_model.manifest.json` and `results/metrics.json`. The artifact is intentionally excluded from Git. For local use, place the verified file at `models/best_model.joblib`.

### Host the verified artifact as a GitHub Release asset

The public repository is [Sadhithyaa0/AgriVision-AI](https://github.com/Sadhithyaa0/AgriVision-AI). Once the verified artifact is available locally:

1. Confirm the model is `models/best_model.joblib` and verify the model file itself in PowerShell from the project root:

   ```powershell
   Get-FileHash .\models\best_model.joblib -Algorithm SHA256
   ```

   Confirm the result is exactly `93f4aa2618e9223e140618225522fb2c07337bdb423b560d6a48215e81f24f43` before packaging. A mismatch means stop and do not publish that file.
2. Create a ZIP outside the repository so it contains exactly one root-level file named `best_model.joblib`:

   ```powershell
   $archivePath = Join-Path $env:TEMP 'best_model.zip'
   Compress-Archive -LiteralPath .\models\best_model.joblib -DestinationPath $archivePath -Force
   ```

   The loader rejects nested paths, extra entries, traversal names, encrypted entries, and archives or extracted models over 512 MB. The ZIP is only a transport container; the configured SHA-256 remains the digest of the extracted `.joblib`, not of `best_model.zip`.
3. Open the repository on GitHub, go to **Releases**, choose **Draft a new release**, enter a release tag (for example, a new version tag you choose), and attach `$archivePath` (`best_model.zip`) as the release asset. Publish the release only after checking the archive contents and model digest. Do not add the model or ZIP to a Git commit.
4. Copy the asset's direct HTTPS download URL. It should follow this form, with your actual release tag substituted:

   ```text
   https://github.com/Sadhithyaa0/AgriVision-AI/releases/download/<release-tag>/best_model.zip
   ```

5. Test that URL in a private/incognito browser window (not signed in to GitHub) and confirm it downloads. Extract the ZIP to a temporary folder and calculate the extracted `best_model.joblib` SHA-256; it must match the digest above.
6. In the Streamlit Community Cloud app's **Settings → Secrets** (or **Advanced settings → Secrets** during initial deployment), add both required entries, substituting the real release tag in the URL:

   ```toml
   AGRIVISION_HYBRID_MODEL_URL = "https://github.com/Sadhithyaa0/AgriVision-AI/releases/download/<release-tag>/best_model.zip"
   AGRIVISION_HYBRID_MODEL_SHA256 = "93f4aa2618e9223e140618225522fb2c07337bdb423b560d6a48215e81f24f43"
   ```

   Save the settings and reboot/redeploy the app so it reads the secrets. Keep secret values out of Git and chat. These are configuration values for the public model URL and integrity digest; do not put a GitHub token in either value.

Both secrets are required for remote model acquisition. If the local artifact is absent and either secret is missing or invalid, the application reports that the hybrid model is unavailable and makes no prediction. When configured, it downloads the ZIP into temporary storage, accepts only the single root-level `best_model.joblib`, verifies that extracted file's SHA-256, and only then makes it available to the loader. A checksum confirms file integrity; it does not establish provenance for a pickle-based `joblib` artifact. Only load the supplied, provenance-checked artifact or another trusted, reviewed source. Streamlit's supported secrets configuration is documented in the [Community Cloud secrets guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management).

The legacy MobileNet backend uses separate variables: `AGRIVISION_MODEL_URL` and `AGRIVISION_MODEL_SHA256`.

## Reproducible inference validation

Install `requirements-dev.txt` and run from the repository root:

```bash
python scripts/validate_hybrid_artifact.py --artifact models/best_model.joblib --image path/to/held-out-leaf.jpg
```

Repeat `--image` for more samples, or pass `--images-dir path/to/held-out-images`. The script checks artifact structure, loads the same ResNet50 feature extractor as the app, validates images with the same 10 MB/type rules, and prints actual per-image output plus artifact/image SHA-256 values and package versions. It computes no aggregate performance metrics. To compare with independently labeled samples, provide a CSV with `image,label` columns using `--labels-csv labels.csv`; paths in that file are relative to the CSV directory unless absolute. `--require-class-coverage` requires at least one supplied labeled image for every `class_names` entry. A report can be saved outside Git, for example `--output work/hybrid-inference-validation.json`.

Minimum samples depend on the validation claim:

- **Inference smoke check:** one valid image is enough to prove the real artifact loads and returns a result for one sample; it does not validate every class or accuracy.
- **Full class-mapping check:** at least one independently labeled held-out image per artifact class, with `--require-class-coverage`. For `C` classes, that means at least `C` images. This only checks coverage and individual outcomes; it does not make a reliable performance estimate.
- **Performance/field validation:** use a larger, representative, independently labeled held-out set designed with agronomic/statistical review. Choose sample size based on the intended claim; do not infer field performance from a tiny smoke set or reuse training images.

## Google Colab training instructions

The included `notebooks/AgriVision_AI_Training.ipynb` trains the preserved MobileNetV3-Small backend and produces a different `.pth` format; it does **not** reproduce the supplied hybrid artifact. The hybrid model was trained on 5,700 images from a 38-class PlantVillage subset (150 samples per class), using a stratified 85:15 train/test split and 5-fold `StratifiedKFold` model selection. The selected Logistic Regression pipeline reports held-out PlantVillage test accuracy `0.952046783625731` (95.20%) and macro F1 `0.9519886892593409`, as recorded in `results/metrics.json`. These are supplied benchmark results, not independent field validation. The original four Colab source files were hash-checked against the supplied provenance record; source was not copied into this project. For any future training, obtain reuse permission or a valid license before incorporating or executing third-party source.

For the legacy notebook: open it in Colab, select a GPU runtime if available, obtain a dataset copy whose terms you have reviewed, set `DATA_DIR`, run all cells, then retain its checkpoint, metrics, class list, dataset provenance, and digest together. The legacy checkpoint is not compatible with the hybrid backend.

## GitHub setup instructions

The existing public repository is [Sadhithyaa0/AgriVision-AI](https://github.com/Sadhithyaa0/AgriVision-AI). To get a fresh local copy, use:

```bash
git clone https://github.com/Sadhithyaa0/AgriVision-AI.git
cd AgriVision-AI
```

`git clone` downloads the existing history and files; `cd` moves into that project folder. To upload reviewed changes from an already-connected checkout, review the staged file list before committing. Do not stage datasets, credentials, virtual environments, or large checkpoints.

```bash
git status
git add app.py .streamlit config core ml services ui tests results requirements.txt requirements-dev.txt requirements-training.txt README.md TECHNICAL_AUDIT.md
git status
git commit -m "Integrate hybrid crop disease inference backend"
git push
```

`git status` shows changed files; `git add` stages only the listed project paths; review the second status before `git commit`; `git push` sends the commit to the configured remote. GitHub authentication should use the browser or Git Credential Manager, never a password or token pasted into chat. The `.gitignore` excludes common credentials, generated files, datasets, model checkpoints, environments, caches, and local outputs.

## Streamlit Community Cloud deployment instructions

1. Push the reviewed project branch to the existing GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and authorize repository access.
3. Create an app using the repository, the selected branch, and root `app.py`.
4. Follow the verified-artifact GitHub Release procedure above and configure both required hybrid model secrets. Do not place the checkpoint in Git. The MobileNet legacy backend uses its separate variable pair.
5. Deploy, open the assigned public URL, and check navigation, image upload, model status, inference when an artifact is configured, disease information, and invalid input handling.

This repository has not been deployed to Community Cloud as part of this implementation. A public deployment URL and deployment success must not be claimed until the hosted app is opened and tested. See the [official Community Cloud deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Project limitations

- The trained classifier is based on a 150-images-per-class PlantVillage subset. Its 95.20% held-out test accuracy and macro F1 are benchmark results from that split, not evidence of equivalent field performance. No dataset or independent field-validation results are included.
- The hybrid training source is not in this checkout; data leakage checks and independent reproduction of the supplied metrics could not be completed from the available files.
- The reference repository does not include a model artifact or a verified `LICENSE` file. This project does not copy its source files.
- PlantVillage-style images are controlled benchmark images and may not represent field conditions, local varieties, mixed symptoms, pests, nutrient stress, or different image capture.
- A classifier only ranks learned classes. The score is shown as an uncalibrated model score, not a calibrated probability of diagnosis.
- Symptom cues are broad inspection prompts, not confirmed disease descriptions or a treatment guide.
- The ResNet50 ImageNet weights may need to download on first run. Community Cloud CPU and memory limits may affect startup and inference time.
- Community Cloud local storage is ephemeral. Uploaded images are not saved; session-only label history disappears when the session ends.

## Future enhancements

- Collect permissioned regionally representative field images and validate with crop specialists.
- Use group-aware splits, per-class error analysis, calibration, and out-of-distribution checks.
- Add source-reviewed, locale-specific extension guidance and accessible multilingual support.
- Evaluate caching, model size, startup time, and mobile usability on Community Cloud.

## Contributors

Contributor names and roles have not been supplied. Add only verified contributors and their agreed roles here.
