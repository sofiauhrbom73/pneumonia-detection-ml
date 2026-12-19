from pathlib import Path

import pytest
import torch
from PIL import Image

from src.predict import INDEX_TO_CLASS, predict_image
from src.train import create_model


def test_predict_image_returns_valid_result(tmp_path):
    image_path = tmp_path / "chest_xray.jpeg"
    Image.new("RGB", (224, 224), color="gray").save(image_path)

    model = create_model()
    model.eval()
    result = predict_image(model, image_path, torch.device("cpu"))

    assert result["predicted_class"] in {"NORMAL", "PNEUMONIA"}
    assert 0.0 <= result["confidence"] <= 1.0
    assert set(result["probabilities"]) == set(INDEX_TO_CLASS.values())
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-6


def test_predict_image_rejects_missing_file(tmp_path):
    model = create_model()

    with pytest.raises(FileNotFoundError, match="Input image not found"):
        predict_image(model, tmp_path / "missing.jpeg", torch.device("cpu"))


def test_predict_image_rejects_invalid_image(tmp_path):
    image_path = tmp_path / "invalid.jpeg"
    image_path.write_text("not an image", encoding="utf-8")
    model = create_model()

    with pytest.raises(ValueError, match="Could not read input image"):
        predict_image(model, image_path, torch.device("cpu"))
