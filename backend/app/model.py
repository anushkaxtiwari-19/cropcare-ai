"""Small, CPU-friendly PyTorch image classifier used for both training and inference."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import nn

IMAGE_SIZE = 224
CHANNEL_MEAN = (0.485, 0.456, 0.406)
CHANNEL_STD = (0.229, 0.224, 0.225)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip = nn.Identity() if in_channels == out_channels and stride == 1 else nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.layers(x) + self.skip(x))


class LeafClassifier(nn.Module):
    """A compact residual CNN. Architecture and preprocessing are shared by train and serve."""
    def __init__(self, num_classes: int):
        super().__init__()
        if num_classes < 2:
            raise ValueError("A classifier requires at least two classes.")
        self.features = nn.Sequential(
            ConvBlock(3, 24, stride=2),
            ConvBlock(24, 48, stride=2),
            ConvBlock(48, 96, stride=2),
            ConvBlock(96, 160, stride=2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.25), nn.Linear(160, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def open_rgb_image(image_bytes: bytes) -> Image.Image:
    """Decode an image defensively, honor EXIF rotation, and reject malformed/huge images."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as original:
            if original.format not in {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}:
                raise ValueError("Use a JPEG, PNG, WebP, BMP, or TIFF plant image.")
            if original.width < 32 or original.height < 32:
                raise ValueError("Image must be at least 32 × 32 pixels.")
            if original.width * original.height > 40_000_000:
                raise ValueError("Image is too large to process (maximum 40 megapixels).")
            return ImageOps.exif_transpose(original).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The uploaded file is not a valid image.") from exc


def preprocess_image(image: Image.Image) -> torch.Tensor:
    resized = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    pixels = (pixels - np.asarray(CHANNEL_MEAN, dtype=np.float32)) / np.asarray(CHANNEL_STD, dtype=np.float32)
    return torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0)


class ModelService:
    """Lazy-loads a trained artifact. No weights means no predictions, not fabricated results."""
    def __init__(self, artifact_path: Path):
        self.artifact_path = artifact_path
        self.model: LeafClassifier | None = None
        self.classes: list[str] = []
        self.metrics: dict[str, Any] = {}
        self.training_summary: dict[str, Any] = {}
        self.load_error: str | None = None

    @property
    def ready(self) -> bool:
        return self.model is not None

    def load(self) -> bool:
        if not self.artifact_path.is_file():
            self.load_error = None
            return False
        try:
            checkpoint = torch.load(self.artifact_path, map_location="cpu", weights_only=True)
            classes = checkpoint.get("class_names")
            state = checkpoint.get("model_state_dict")
            if not isinstance(classes, list) or len(classes) < 2 or not isinstance(state, dict):
                raise ValueError("Model artifact is missing trained class metadata or weights.")
            model = LeafClassifier(len(classes))
            model.load_state_dict(state)
            model.eval()
            self.model = model
            self.classes = classes
            self.metrics = checkpoint.get("validation_metrics", {})
            self.training_summary = checkpoint.get("training_summary", {})
            self.load_error = None
            return True
        except Exception as exc:
            self.model = None
            self.load_error = f"The saved model could not be loaded: {exc}"
            return False

    def predict(self, image: Image.Image) -> list[dict[str, float | str]]:
        if not self.ready or self.model is None:
            raise RuntimeError("The trained model is not available. Add training data and train the model first.")
        with torch.inference_mode():
            logits = self.model(preprocess_image(image))
            probabilities = torch.softmax(logits[0], dim=0).cpu().numpy()
        order = np.argsort(probabilities)[::-1]
        return [{"class_name": self.classes[int(i)], "probability": float(probabilities[i])} for i in order]
