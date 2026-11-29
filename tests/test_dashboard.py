from __future__ import annotations

import json

import pytest

from ui.dashboard import load_metrics


def test_saved_metrics_report_contains_comparison_and_held_out_results():
    metrics = load_metrics("results/metrics.json")
    selected = metrics["best_model"]
    assert len(metrics["class_names"]) == 38
    assert selected["model"] == "Logistic Regression"
    assert selected["held_out_test_accuracy"] == pytest.approx(0.952046783625731)
    assert selected["held_out_test_macro_f1"] == pytest.approx(0.9519886892593409)
    assert len(metrics["cv_results"]) == 4


def test_missing_metric_fields_are_rejected(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({"cv_results": [{"model": "test"}], "best_model": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing or invalid"):
        load_metrics(path)
