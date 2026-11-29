"""Cautious, label-aware explanations for classifier outputs."""

from __future__ import annotations


def format_label(label: str) -> str:
    crop, _, condition = label.partition("___")
    return f"{crop.replace('_', ' ')} · {condition.replace('_', ' ')}" if condition else label.replace("_", " ")


def describe_label(label: str) -> list[str]:
    _, separator, condition = label.partition("___")
    if not separator:
        return ["This category name came from the model's training labels; it is not an expert diagnosis."]
    if condition.lower() == "healthy":
        return ["The model matched this image to its healthy training category. Other crop stresses may look similar or may not be represented."]
    return [
        f"The model matched visual patterns to the training label “{condition.replace('_', ' ')}.” This is a screening result, not confirmation.",
        "Compare several plants and inspect both sides of the leaves. Ask a local agricultural extension service or crop specialist before treatment decisions.",
    ]
