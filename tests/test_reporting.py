from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

from services.reporting import create_screening_pdf
from ml.hybrid_predictor import RankedLabel


def test_screening_pdf_contains_real_result_and_valid_xref():
    prediction = SimpleNamespace(
        predicted_label="Apple___Apple_scab",
        crop="Apple",
        condition="Apple scab",
        plant_status="diseased_or_unknown",
        model_name="Logistic Regression",
        model_score=0.82,
        alternatives=(
            RankedLabel("Apple___Apple_scab", 0.82),
            RankedLabel("Apple___Black_rot", 0.11),
        ),
    )
    pdf = create_screening_pdf(
        prediction=prediction,
        guidance={"Symptoms to inspect": "Look for spots.", "General prevention": "Monitor the crop."},
        explanations=["This is a screening result."],
        generated_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
    )

    assert pdf.startswith(b"%PDF-1.4")
    assert b"Apple scab" in pdf
    assert b"uncalibrated model score" in pdf
    assert b"require additional field validation" in pdf
    assert pdf.endswith(b"%%EOF\n")
    xref_offset = int(pdf.split(b"startxref\n", 1)[1].splitlines()[0])
    assert pdf[xref_offset:xref_offset + 4] == b"xref"
