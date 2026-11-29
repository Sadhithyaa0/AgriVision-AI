# Tests

Run the automated test suite from the repository root after installing `requirements-dev.txt`:

```bash
python -m pytest -q
```

The test configuration limits discovery to `tests/` so virtual environments and temporary validation files are not scanned. The suite covers 2,100-feature output shape and ordering, reference preprocessing, classifier class mapping, missing or malformed model artifacts, invalid/corrupt/oversized uploads, saved-metric validation, PDF structure, and Streamlit navigation. On Windows, the Streamlit AppTest checks are opt-in with `$env:AGRIVISION_RUN_APPTEST='1'` in PowerShell because some managed shells block Streamlit's asyncio self-pipe. A real-artifact inference smoke test is skipped unless `AGRIVISION_TEST_MODEL_PATH` points to a reviewed, trusted compatible artifact; the ResNet50 ImageNet weights must also be available.

For a supplied model, use [`scripts/validate_hybrid_artifact.py`](../scripts/validate_hybrid_artifact.py) to produce actual per-image inference records. The script does not compute aggregate metrics; add an independently labeled sample CSV only when you have the corresponding ground truth.
