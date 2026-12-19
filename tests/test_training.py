import pytest
import torch
from torch import nn

from src.evaluate import calculate_metrics
from src.preprocessing import (
    CLASS_TO_INDEX,
    get_evaluation_transforms,
    get_train_transforms,
)
from src.train import create_model


def test_create_model_has_two_outputs():
    model = create_model()

    assert isinstance(model.classifier, nn.Linear)
    assert model.classifier.out_features == 2


def test_create_model_accepts_evaluation_batch():
    model = create_model()
    model.eval()
    batch = torch.randn(2, 3, 224, 224)

    with torch.no_grad():
        output = model(batch)

    assert output.shape == (2, 2)


@pytest.mark.parametrize(
    "transform",
    [get_train_transforms(), get_evaluation_transforms()],
)
def test_image_transforms_output_tensor(transform):
    image = torch.randint(0, 255, (224, 224, 3), dtype=torch.uint8)
    from PIL import Image

    tensor = transform(Image.fromarray(image.numpy(), mode="RGB"))

    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (3, 224, 224)


def test_class_mapping_contains_two_labels():
    assert CLASS_TO_INDEX == {"NORMAL": 0, "PNEUMONIA": 1}


def test_calculate_metrics_handles_small_dataset():
    labels = [0, 1, 1, 0]
    predictions = [0, 1, 0, 0]
    probabilities = [0.1, 0.8, 0.4, 0.2]

    metrics = calculate_metrics(labels, predictions, probabilities)

    assert set(metrics) == {
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
    }
    assert all(0.0 <= value <= 1.0 for value in metrics.values())
