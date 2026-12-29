from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn

from .preprocessing import CLASS_TO_INDEX

if TYPE_CHECKING:
    from transformers import ViTForImageClassification


VIT_CHECKPOINT = "google/vit-base-patch16-224"
VIT_REVISION = "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3"


class ViTClassifier(nn.Module):
    def __init__(self, model: "ViTForImageClassification"):
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=images, return_dict=True).logits


def create_vit_classifier(pretrained: bool = True) -> ViTClassifier:
    from transformers import ViTConfig, ViTForImageClassification

    if pretrained:
        model, loading_info = ViTForImageClassification.from_pretrained(
            VIT_CHECKPOINT, revision=VIT_REVISION, output_loading_info=True
        )
        problems = {
            key: value for key, value in loading_info.items()
            if key in {"missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"} and value
        }
        if problems:
            raise RuntimeError(f"Pretrained ViT weights did not load completely: {problems}")
        model.classifier = nn.Linear(model.classifier.in_features, 2)
        model.config.id2label = {0: "NORMAL", 1: "PNEUMONIA"}
        model.config.label2id = CLASS_TO_INDEX.copy()
    else:
        model = ViTForImageClassification(ViTConfig(
            num_labels=2, id2label={0: "NORMAL", 1: "PNEUMONIA"},
            label2id=CLASS_TO_INDEX.copy(),
        ))
    return ViTClassifier(model)


def save_vit_checkpoint(
    model: ViTClassifier, output_path: str | Path, epoch: int, validation_loss: float
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": "vit",
            "model_config": model.model.config.to_dict(),
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "validation_loss": validation_loss,
            "class_to_index": CLASS_TO_INDEX.copy(),
        },
        path,
    )
    return path


def load_vit_checkpoint(model_path: str | Path, device) -> tuple[ViTClassifier, dict]:
    from transformers import ViTConfig, ViTForImageClassification

    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Saved model not found: {path}")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["architecture"] != "vit" or checkpoint["class_to_index"] != CLASS_TO_INDEX:
            raise ValueError("Checkpoint architecture or class mapping is not valid for ViT")
        config = ViTConfig.from_dict(checkpoint["model_config"])
        if config.num_labels != 2:
            raise ValueError("ViT checkpoint must contain two output classes")
        model = ViTClassifier(ViTForImageClassification(config))
        model.load_state_dict(checkpoint["model_state_dict"])
    except (KeyError, TypeError, RuntimeError, OSError) as error:
        raise ValueError(f"Invalid ViT checkpoint: {path}") from error
    model.to(device)
    model.eval()
    return model, checkpoint
