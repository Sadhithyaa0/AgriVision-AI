"""Small dependency-free PDF report generation for a completed screening."""

from __future__ import annotations

from datetime import datetime, timezone
import textwrap
import unicodedata


def _pdf_text(value: object) -> str:
    """Convert user/model text to safe printable characters for built-in PDF fonts."""
    normalized = unicodedata.normalize("NFKD", str(value)).encode("ascii", "replace").decode("ascii")
    return "".join(char if char.isprintable() else " " for char in normalized)


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def create_screening_pdf(
    *,
    prediction,
    guidance: dict[str, str],
    explanations: list[str],
    generated_at: datetime | None = None,
) -> bytes:
    """Return a one-page PDF containing the real result and its caveats."""
    generated_at = generated_at or datetime.now(timezone.utc)
    healthy = prediction.plant_status == "healthy"
    status = "HEALTHY TRAINING-LABEL MATCH" if healthy else "POTENTIAL DISEASE PATTERN FLAGGED"
    score = (
        f"{prediction.model_score:.1%} (uncalibrated model score; not a diagnosis probability)"
        if prediction.model_score is not None
        else "Not supplied by this classifier"
    )

    commands = [
        "q", "0.965 0.961 0.933 rg", "0 0 612 792 re f",
        "0.086 0.239 0.196 rg", "0 672 612 120 re f", "Q",
    ]

    def line(text: object, y: float, *, size: int = 10, color: tuple[float, float, float] = (0.13, 0.20, 0.16), bold: bool = False) -> None:
        clean = _pdf_text(text)
        font = "F2" if bold else "F1"
        commands.append(
            f"BT /{font} {size} Tf {color[0]:.3f} {color[1]:.3f} {color[2]:.3f} rg "
            f"1 0 0 1 48 {y:.1f} Tm ({_escape(clean)}) Tj ET"
        )

    line("AGRIVISION AI", 743, size=12, color=(0.86, 0.91, 0.85), bold=True)
    line("LEAF SCREENING REPORT", 704, size=22, color=(1, 1, 1), bold=True)
    line("A machine-learning screening prompt for follow-up inspection", 684, size=9, color=(0.87, 0.92, 0.88))

    y = 642

    def section(title: str) -> None:
        nonlocal y
        line(title.upper(), y, size=9, color=(0.26, 0.40, 0.31), bold=True)
        y -= 19

    def paragraph(value: object, *, width: int = 92, size: int = 9) -> None:
        nonlocal y
        wrapped = textwrap.wrap(_pdf_text(value), width=width) or [""]
        for part in wrapped:
            line(part, y, size=size)
            y -= 14

    section("Screening result")
    status_color = (0.15, 0.39, 0.22) if healthy else (0.50, 0.32, 0.12)
    line(status, y, size=12, color=status_color, bold=True)
    y -= 22
    paragraph(f"Predicted crop: {prediction.crop}")
    paragraph(f"Predicted condition: {prediction.condition}")
    paragraph(f"Model: {prediction.model_name}")
    paragraph(f"Model score: {score}")
    paragraph(f"Generated: {generated_at.astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    y -= 7

    if prediction.alternatives:
        section("Other ranked training labels")
        for rank, item in enumerate(prediction.alternatives[1:3], start=2):
            alt_score = f" — {item.model_score:.1%} uncalibrated score" if item.model_score is not None else ""
            paragraph(f"{rank}. {item.label}{alt_score}")
        y -= 5

    section("How to interpret this result")
    for explanation in explanations:
        paragraph(explanation, width=94, size=8)
    y -= 4

    section("Inspection and general prevention")
    paragraph(f"Symptoms to inspect: {guidance['Symptoms to inspect']}", width=94, size=8)
    paragraph(f"General prevention: {guidance['General prevention']}", width=94, size=8)
    y -= 7

    # The limitation panel has a fixed position at the page bottom and remains
    # visible regardless of the length of the label/guidance text above it.
    commands.extend(["q", "0.89 0.93 0.88 rg", "38 42 536 78 re f", "Q"])
    line("IMPORTANT LIMITATION", 101, size=8, color=(0.09, 0.23, 0.18), bold=True)
    line("PlantVillage-trained models require additional field validation before agricultural deployment.", 85, size=8)
    line("This closed-set screening result is not a confirmed diagnosis or treatment recommendation.", 70, size=8)
    line("Confirm uncertain findings with a qualified local agricultural professional.", 55, size=8)

    stream = ("\n".join(commands) + "\n").encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    ]
    pdf = bytearray(b"%PDF-1.4\n% AgriVision AI report\n")
    offsets = [0]
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{number} 0 obj\n".encode("ascii"))
        pdf.extend(obj)
        pdf.extend(b"\nendobj\n")
    xref_start = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF\n".encode("ascii")
    )
    return bytes(pdf)
