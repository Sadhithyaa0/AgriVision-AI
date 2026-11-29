# AgriVision AI

AI-powered crop disease detection and agricultural decision-support platform using deep learning, PyTorch, MobileNetV3 and Streamlit.

> **Field-use disclaimer:** PlantVillage-trained models require additional field validation before agricultural deployment. Results from this prototype are not a diagnosis or treatment instruction. Consult a qualified local agricultural extension professional before taking crop-protection action.

## Project overview

AgriVision AI is an image-classification application scaffold for exploring crop leaf health. It accepts a leaf photo, runs a checksum-verified MobileNetV3-Small checkpoint, and displays the leading trained labels with cautious context. This repository starts without a dataset or trained checkpoint. Training instructions are provided in the Colab notebook; predictions remain unavailable until a real compatible checkpoint is configured.

## Problem statement

Crop disease symptoms can be difficult to recognize early, while access to expert advice varies by location. A photo-based tool can help users organize an initial observation, but images, lighting, crop varieties, and local disease prevalence vary. A classifier trained on controlled images can be misleading when used as a field diagnosis.

## Proposed solution

Provide an accessible Streamlit interface that screens leaf photos against labels learned from a documented training run. Verify the checkpoint checksum before loading it, show ranked scores as model outputs, and direct users to expert review for decisions. The current project is a research and education prototype, not an agronomic service.

## Key features

- Streamlit app at the repository root for Community Cloud.
- MobileNetV3-Small PyTorch inference with image normalization aligned to the notebook.
- SHA-256 validation for externally hosted checkpoints.
- JPG, PNG, and WebP upload handling with size limits and readable errors.
- Ranked model outputs, label-aware context, and a prominent field-validation warning.
- Google Colab training notebook with saved evaluation metrics and checkpoint generation.
- No upload or prediction persistence; no database credentials or secrets required.

## Screenshots

Screenshots will be added after the application is run with a trained checkpoint. The starter workspace had no model or prior running deployment, so no working prediction screenshot is available yet.

## Technology stack

Python, Streamlit, PyTorch, Torchvision, MobileNetV3-Small, Pillow, Jupyter/Google Colab, Git, and GitHub.

## System architecture

```text
Browser upload
    -> Streamlit app.py (size/type checks, EXIF orientation)
    -> checksum-pinned checkpoint acquisition
    -> MobileNetV3-Small inference (CPU-compatible)
    -> top trained labels + cautious informational copy

Colab notebook -> trained state-dict checkpoint + class labels + evaluation artifacts
               -> GitHub Release or external HTTPS storage
               -> AGRIVISION_MODEL_URL + AGRIVISION_MODEL_SHA256 secrets
```

No SQLite database is used. Uploaded images and predictions are not stored. Local files on Community Cloud must not be treated as persistent storage.

## Design-thinking methodology

1. **Empathize:** Consider growers and learners who need an accessible first look, including limited bandwidth and mobile use.
2. **Define:** A classifier can rank visual similarity but cannot establish diagnosis or treatment safely by itself.
3. **Ideate:** Use a lightweight model, plain-language output, expert escalation, and a clear account of model scope.
4. **Prototype:** Provide a responsive Streamlit screen and a reproducible training notebook.
5. **Test:** Evaluate held-out data, test varied field photos and devices, and involve local crop specialists before any agricultural use. No field validation is claimed by this repository.

## Dataset information

The notebook expects the original PlantVillage-style folder structure, with one subfolder per class and images beneath it. The dataset is a controlled image benchmark commonly described as 38 crop/disease/healthy classes. This project does not bundle or redistribute dataset images. Download a copy from the linked upstream sources and review the terms that apply to that specific copy before training.

## Dataset attribution and licensing

PlantVillage dataset files and mirrors may have different or unclear terms. The upstream `spMohanty/PlantVillage-Dataset` GitHub repository requests citation but does not provide a clear dataset license file. The linked Hugging Face `mohanty/PlantVillage` dataset card states CC BY-SA 3.0. Check the exact source and current license before use or redistribution; preserve attribution and comply with ShareAlike terms when applicable. Do not assume the paper's license automatically licenses its image dataset.

If using PlantVillage, cite: S. P. Mohanty, D. P. Hughes, and M. Salathé, “Using Deep Learning for Image-Based Plant Disease Detection,” *Frontiers in Plant Science*, 7:1419 (2016), [doi:10.3389/fpls.2016.01419](https://doi.org/10.3389/fpls.2016.01419). Sources: [upstream dataset repository](https://github.com/spMohanty/PlantVillage-Dataset), [Hugging Face dataset card](https://huggingface.co/datasets/mohanty/PlantVillage).

## Machine learning methodology

The notebook fine-tunes a pretrained MobileNetV3-Small image classifier. It expects class-named directories, makes a reproducible per-class train/validation/test split, applies training-only augmentation, and selects the best checkpoint by validation accuracy. It reports test accuracy, macro precision/recall/F1, and a classification report after training. Those values are computed by the notebook for the specific run; this README does not claim performance metrics.

## Model evaluation metrics

No training run or evaluation has been supplied yet. Therefore, no accuracy, precision, recall, or F1 score is claimed. Run the notebook and review its held-out test report before describing model performance. A random image-level split can still overstate generalization when near-duplicate or same-leaf images cross splits; use group-aware splits and field data for stronger validation.

## Installation instructions

Install Python 3.11 or newer, Git, and the dependencies in `requirements.txt`. The pinned CPU-compatible PyTorch/Torchvision packages are intended for a small Streamlit deployment; GPU training is better suited to Colab.

```bash
git clone https://github.com/<YOUR_GITHUB_USERNAME>/AgriVision-AI.git
cd AgriVision-AI
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Then install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Local execution instructions

Run from the repository root:

```bash
streamlit run app.py
```

The home page and navigation work without model weights. Image uploads are validated; inference reports that it is unavailable until a compatible trained checkpoint is present. To use a local checkpoint, place the notebook-generated `mobilenetv3_plantvillage.pth` at `models/mobilenetv3_plantvillage.pth`. Do not commit it. For external storage, set both `AGRIVISION_MODEL_URL` and `AGRIVISION_MODEL_SHA256` in your environment.

## Google Colab training instructions

1. Open `notebooks/AgriVision_AI_Training.ipynb` in Google Colab.
2. Select a GPU runtime if available.
3. Obtain the dataset from a source whose terms you have reviewed. Upload or mount it so the root contains one folder per class. Set `DATA_DIR` in the notebook.
4. Run all cells. The notebook creates a checkpoint, class list, test metrics, and a SHA-256 file under `artifacts/`.
5. Keep the full metrics and dataset provenance with the release. Store the checkpoint as a GitHub Release asset or approved external storage; do not commit a large binary in Git history.
6. Copy the final file's HTTPS download URL and SHA-256 to Streamlit secrets as `AGRIVISION_MODEL_URL` and `AGRIVISION_MODEL_SHA256`.

## GitHub setup instructions

Create a public or private GitHub repository named `AgriVision-AI` with description: “AI-powered crop disease detection and agricultural decision-support platform using deep learning, PyTorch, MobileNetV3 and Streamlit.” When creating it, leave GitHub's initialize-with-README option unchecked because this project already has files. This working folder already has a local Git history and commit. After creating the empty remote repository, run these two commands from this folder:

```bash
git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/AgriVision-AI.git
git push -u origin main
```

`git remote add` connects this local project to the GitHub repository; `git push -u origin main` uploads the saved `main` branch and sets GitHub as its default upstream. Replace the username placeholder with your actual account name. GitHub may open its normal sign-in flow.

If you are starting from a downloaded source archive in a new folder instead of this already-initialized working folder, use these setup commands first:

```bash
git init -b main
git add .
git status
git commit -m "Prepare AgriVision AI application"
```

`git init` starts version history; `git add .` stages files; `git status` lets you check what will be included; `git commit` saves a local snapshot. Never stage secrets or datasets. The `.gitignore` excludes common sensitive and generated files.

## Streamlit Community Cloud deployment instructions

1. Push this repository to GitHub.
2. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and authorize repository access.
3. Choose **Create app**, select `AgriVision-AI`, the `main` branch, and root `app.py`.
4. Add app secrets `AGRIVISION_MODEL_URL` and `AGRIVISION_MODEL_SHA256` for a trained checkpoint. The values must point to the exact same file; the app verifies the digest before loading. No secrets are needed for the no-model informational home page.
5. Deploy and open the assigned public `*.streamlit.app` URL.
6. Check navigation, upload a valid image, confirm the model loads, run a prediction, review the information and warnings, then try a corrupt image and an oversized file.

A deployment URL is not available until an authenticated account creates the app. A local scaffold is not evidence of successful public deployment. See the [official Community Cloud deploy guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Project limitations

- No dataset, trained checkpoint, measured metrics, field validation, or public deployment is present in the initial project workspace.
- PlantVillage images are controlled benchmark images and may not represent field conditions, local varieties, mixed symptoms, pests, nutrient stress, or image capture differences.
- The classifier only ranks its trained classes; its score is not a calibrated field-diagnosis probability.
- Label explanations are intentionally cautious and are not a treatment guide.
- The app requires an accessible HTTPS checkpoint URL and checksum for hosted inference; Community Cloud CPU and resource limits may affect model load time.
- Community Cloud local storage is ephemeral. This starter app does not persist images or predictions.

## Future enhancements

- Collect permissioned, regionally representative field images and perform external validation with agronomists.
- Use group-aware dataset splits, calibration, out-of-distribution checks, and per-class error analysis.
- Add source-reviewed, locale-specific extension guidance and accessible multilingual support.
- Improve image guidance for blur, framing, and lighting; test on low-cost mobile devices.
- Add an opt-in managed storage service only with clear retention and privacy controls.

## Contributors

Project contributors have not been supplied. Add verified names and roles here; no contributor names are invented.
