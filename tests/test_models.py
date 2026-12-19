import torch

from src.models import (
    create_densenet121,
    load_checkpoint,
    save_checkpoint,
)


def test_create_densenet121_returns_two_classes():
    model = create_densenet121()

    assert model.classifier.out_features == 2


def test_save_and_load_checkpoint(tmp_path):
    model = create_densenet121()
    checkpoint_path = tmp_path / "densenet121.pth"

    saved_path = save_checkpoint(
        model,
        checkpoint_path,
        epoch=3,
        validation_loss=0.25,
    )
    loaded_model, checkpoint = load_checkpoint(
        saved_path,
        torch.device("cpu"),
    )

    assert saved_path.is_file()
    assert loaded_model.training is False
    assert checkpoint["epoch"] == 3
    assert checkpoint["validation_loss"] == 0.25
