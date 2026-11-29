"""Validate user-uploaded images and preserve preview/inference RGB inputs."""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}


class ImageValidationError(ValueError):
    """The user upload is not a supported, safe-to-process image."""


@dataclass(frozen=True)
class ValidatedImage:
    original_rgb: Image.Image
    preview_rgb: Image.Image
    image_format: str
    size_bytes: int


def validate_image_bytes(data: bytes, *, max_bytes: int = MAX_UPLOAD_BYTES) -> ValidatedImage:
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise ImageValidationError("Choose a non-empty JPG, PNG, or WebP image.")
    if len(data) > max_bytes:
        raise ImageValidationError(f"The image is larger than {max_bytes // (1024 * 1024)} MB. Resize it and try again.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as probe:
                image_format = (probe.format or "").upper()
                if image_format not in SUPPORTED_FORMATS:
                    raise ImageValidationError("Use a JPG, PNG, or WebP image.")
                if probe.width * probe.height > MAX_IMAGE_PIXELS:
                    raise ImageValidationError("The image dimensions are too large to process safely.")
                probe.verify()
            with Image.open(io.BytesIO(data)) as source:
                source.load()
                original_rgb = source.convert("RGB").copy()
                # The UI preview honors EXIF orientation. The backend uses the
                # stored RGB pixels as the reference training extractor does.
                preview_rgb = ImageOps.exif_transpose(source).convert("RGB").copy()
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageValidationError("This file could not be read as a valid image. Try a different JPG, PNG, or WebP file.") from exc
    return ValidatedImage(original_rgb, preview_rgb, image_format, len(data))
