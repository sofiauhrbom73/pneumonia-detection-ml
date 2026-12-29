from pathlib import Path

import torch
from torch import nn
from torchvision import models


def create_densenet121(num_classes: int = 2, pretrained: bool = False) -> nn.Module:
    weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.densenet121(weights=weights)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model


def save_checkpoint(
    model: nn.Module,
    output_path: str | Path,
    epoch: int,
    validation_loss: float,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "validation_loss": validation_loss,
            "class_to_index": {"NORMAL": 0, "PNEUMONIA": 1},
        },
        path,
    )
    return path


def load_checkpoint(
    model_path: str | Path,
    device,
) -> tuple[nn.Module, dict]:
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Saved model not found: {path}")

    try:
        checkpoint = torch.load(path, map_location=device)
        model_state = checkpoint["model_state_dict"]
    except (KeyError, RuntimeError, OSError) as error:
        raise ValueError(f"Invalid model checkpoint: {path}") from error

    model = create_densenet121()
    try:
        model.load_state_dict(model_state)
    except RuntimeError as error:
        raise ValueError("Model weights do not match DenseNet121") from error

    model.to(device)
    model.eval()
    return model, checkpoint
