import pytest
import torch
from torch import nn

from src import fold_data
from src.models import load_checkpoint
from src.predict import predict_image
from src.preprocessing import get_evaluation_transforms, get_train_transforms
from src.train_cv import evaluate_fold, run_cross_validation


@pytest.mark.integration
def test_synthetic_cv_training_checkpoint_and_prediction(synthetic_cv_data, monkeypatch):
    monkeypatch.setattr(fold_data, "get_train_transforms", lambda: get_train_transforms(64))
    monkeypatch.setattr(fold_data, "get_evaluation_transforms", lambda: get_evaluation_transforms(64))
    original_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        output = synthetic_cv_data / "results"
        report = run_cross_validation(
            synthetic_cv_data, "data/cv_folds_mapped.csv", output,
            epochs=1, batch_size=2, weights="random",
        )
        device = torch.device(report["device"])
        model, checkpoint = load_checkpoint(output / "fold_1.pth", device)
        _, validation = fold_data.create_fold_loaders(
            synthetic_cv_data, "data/cv_folds_mapped.csv", 1, 2
        )
        loss, metrics = evaluate_fold(model, validation, nn.CrossEntropyLoss(), device)
        prediction = predict_image(model, synthetic_cv_data / "data" / "f1_NORMAL.png", device)
    finally:
        torch.set_num_threads(original_threads)

    assert len(report["folds"]) == 3
    assert checkpoint["epoch"] == 1
    assert loss == pytest.approx(report["folds"][0]["validation_loss"])
    assert metrics == pytest.approx(report["folds"][0]["metrics"])
    assert prediction["predicted_class"] in {"NORMAL", "PNEUMONIA"}
    assert sum(prediction["probabilities"].values()) == pytest.approx(1.0)
