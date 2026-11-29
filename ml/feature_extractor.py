"""ResNet50 embeddings and the reference 52 handcrafted colour features."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import models

from ml.preprocessing import preprocess_resnet_image

FEATURE_DIM = 2100
CNN_FEATURE_DIM = 2048
HISTOGRAM_BINS = 8
EPSILON = 1e-7


def handcrafted_colour_features(image: Image.Image) -> np.ndarray:
    """Return RGB(24), HSV(24), then green/yellow/brown/dark ratios (4).

    This follows the public reference extractor's bin ranges, normalization,
    masks and feature ordering. Histograms and ratios use the original-sized
    RGB pixels, rather than the square ResNet input.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] == 0 or rgb.shape[1] == 0:
        raise ValueError("Expected a non-empty RGB image.")

    rgb_histograms: list[np.ndarray] = []
    for channel in range(3):
        histogram, _ = np.histogram(rgb[:, :, channel], bins=HISTOGRAM_BINS, range=(0, 256))
        histogram = histogram.astype(np.float32)
        histogram /= histogram.sum() + EPSILON
        rgb_histograms.append(histogram)

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hsv_histograms: list[np.ndarray] = []
    for channel, bounds in enumerate(((0, 181), (0, 256), (0, 256))):
        histogram, _ = np.histogram(
            hsv_u8[:, :, channel], bins=HISTOGRAM_BINS, range=bounds
        )
        histogram = histogram.astype(np.float32)
        histogram /= histogram.sum() + EPSILON
        hsv_histograms.append(histogram)

    rgb_float = rgb.astype(np.float32) / 255.0
    red, green, blue = rgb_float[:, :, 0], rgb_float[:, :, 1], rgb_float[:, :, 2]
    green_ratio = float(green.mean() / (((red + blue) / 2.0).mean() + EPSILON))

    bgr_float = bgr.astype(np.float32) / 255.0
    hsv_float = cv2.cvtColor(bgr_float, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv_float)
    total_pixels = hue.size
    yellow_ratio = float(
        (((hue >= 20) & (hue <= 70) & (saturation > 0.3)).sum()) / total_pixels
    )
    brown_ratio = float(
        (((hue >= 5) & (hue <= 30) & (saturation > 0.3) & (value < 0.6)).sum())
        / total_pixels
    )
    dark_ratio = float(((value < 0.3).sum()) / total_pixels)

    result = np.concatenate(
        [
            *rgb_histograms,
            *hsv_histograms,
            np.asarray([green_ratio, yellow_ratio, brown_ratio, dark_ratio], dtype=np.float32),
        ]
    ).astype(np.float32)
    if result.shape != (52,) or not np.isfinite(result).all():
        raise ValueError("Handcrafted colour extraction produced invalid features.")
    return result


class FeatureExtractor:
    """Extract 2,100 float32 features using an ImageNet ResNet50 backbone."""

    def __init__(self, device: str | torch.device = "cpu", backbone=None):
        self.device = torch.device(device)
        if backbone is None:
            # Torchvision's official weight enum includes hash checking for the
            # downloaded ImageNet weights. These weights must match training.
            backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            backbone.fc = torch.nn.Identity()
        self.backbone = backbone.to(self.device)
        self.backbone.eval()

    @property
    def feature_dim(self) -> int:
        return FEATURE_DIM

    @torch.inference_mode()
    def extract(self, image: Image.Image) -> np.ndarray:
        """Extract CNN then RGB histogram, HSV histogram, and four ratios."""
        rgb = image.convert("RGB")
        tensor = preprocess_resnet_image(rgb).unsqueeze(0).to(self.device)
        embedding_tensor = self.backbone(tensor)
        if tuple(embedding_tensor.shape) != (1, CNN_FEATURE_DIM):
            raise ValueError("ResNet50 must return a tensor shaped (1, 2,048).")
        embedding = embedding_tensor.detach().to("cpu").numpy()[0].astype(np.float32)
        if not np.isfinite(embedding).all():
            raise ValueError("ResNet50 must return exactly 2,048 finite features.")
        colours = handcrafted_colour_features(rgb)
        combined = np.concatenate((embedding, colours)).astype(np.float32)
        if combined.shape != (FEATURE_DIM,) or not np.isfinite(combined).all():
            raise ValueError("Hybrid feature extraction must return 2,100 finite features.")
        return combined
