"""Image preparation shared by hybrid training and inference.

The reference pipeline converts the stored image to RGB, warps it to 224x224
for ResNet50, and computes colour features from the unresized RGB pixels.
"""

from __future__ import annotations

from PIL import Image
from torchvision import transforms

RESNET_INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_RESNET_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((RESNET_INPUT_SIZE, RESNET_INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)


def as_rgb(image: Image.Image) -> Image.Image:
    """Return an independent RGB image without resizing or cropping it."""
    return image.convert("RGB")


def preprocess_resnet_image(image: Image.Image):
    """Apply the reference ResNet preprocessing to an RGB PIL image."""
    return _RESNET_TRANSFORM(as_rgb(image))
