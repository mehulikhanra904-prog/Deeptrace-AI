"""Optional trained image classifier integration.

The model is only active when DEEPTRACE_IMAGE_MODEL_PATH points to a checkpoint
created by scripts/train_image_model.py. Without weights, the API explicitly
reports that ML inference is unavailable and does not invent a prediction.
"""
from pathlib import Path
import os
from typing import Any

import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image

MODEL_PATH = os.getenv("DEEPTRACE_IMAGE_MODEL_PATH", "").strip()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_CLASSES = ["fake", "real"]
_model: nn.Module | None = None
_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def _load_model() -> nn.Module:
    global _model
    if _model is not None:
        return _model
    if not MODEL_PATH or not Path(MODEL_PATH).is_file():
        raise FileNotFoundError(
            "Trained image model weights are not configured. "
            "Set DEEPTRACE_IMAGE_MODEL_PATH to a trained checkpoint."
        )
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    checkpoint: Any = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    _model = model
    return model


def predict_image(path: str) -> dict:
    model = _load_model()
    with Image.open(path) as image:
        tensor = _transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()
    predicted_index = int(max(range(len(probabilities)), key=lambda i: probabilities[i]))
    return {
        "available": True,
        "model": "EfficientNet-B0 (project-trained checkpoint)",
        "prediction": _CLASSES[predicted_index],
        "probabilities": {
            "fake": round(float(probabilities[0]), 4),
            "real": round(float(probabilities[1]), 4),
        },
        "device": str(DEVICE),
        "warning": "Model scores are not proof. Validate on independent data and report dataset limitations."
    }
