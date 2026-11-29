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


def guidance_for_label(label: str) -> dict[str, str]:
    """Return cautious symptom cues and non-chemical monitoring guidance.

    The cues are broad visual prompts derived from the class-name wording,
    rather than a crop-specific diagnostic or treatment recommendation.
    """
    _, separator, raw_condition = label.partition("___")
    condition = (raw_condition if separator else label).lower().replace("_", " ")
    if condition.strip() == "healthy":
        return {
            "Symptoms to inspect": "The model matched a healthy training label. This does not rule out early disease, pests, nutrient stress, or conditions outside the training classes.",
            "General prevention": "Continue routine crop monitoring and use locally recommended sanitation, planting-material, and integrated pest-management practices.",
        }

    if "powdery mildew" in condition:
        symptom = "Look for white or gray powder-like growth on leaf surfaces; similar residue or stress can have other causes."
    elif "rust" in condition:
        symptom = "Look for yellow, orange, or brown raised/powdery spots, often on leaf surfaces; confirm against a crop-specific extension source."
    elif "mosaic" in condition or "yellow leaf curl" in condition:
        symptom = "Look for mottled leaf colour, yellowing, or curling; several viruses and non-infectious stresses can look similar."
    elif "powdery" in condition:
        symptom = "Look for pale or powder-like surface changes and compare with a crop-specific reference."
    elif "spot" in condition or "scab" in condition:
        symptom = "Look for localized leaf marks or lesions; their shape, margins, and distribution need crop-specific confirmation."
    elif "blight" in condition or "rot" in condition or "canker" in condition:
        symptom = "Look for expanding damaged or discoloured tissue; the affected plant part and pattern vary by crop and cause."
    elif "curl" in condition:
        symptom = "Look for leaf rolling, distortion, or curling, which can also result from heat, water stress, pests, or herbicide injury."
    else:
        symptom = "Inspect both leaf surfaces and nearby plants for discoloration, spots, distortion, or other changes matching this training label."

    return {
        "Symptoms to inspect": symptom,
        "General prevention": "Monitor plants regularly, keep tools and reusable containers clean, and follow crop- and disease-specific guidance from a local agricultural extension service. Avoid treatment decisions based on this model output alone.",
    }
