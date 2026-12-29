import pytest
import torch
from torch import nn
from transformers import ViTConfig, ViTForImageClassification

from src import fold_data, train_cv, vit_model
from src.preprocessing import get_vit_evaluation_transforms, get_vit_train_transforms
from src.vit_model import (
    VIT_CHECKPOINT,
    VIT_REVISION,
    ViTClassifier,
    create_vit_classifier,
    load_vit_checkpoint,
    save_vit_checkpoint,
)


def tiny_vit(num_labels=2):
    labels = (
        {"id2label": {0: "NORMAL", 1: "PNEUMONIA"}, "label2id": {"NORMAL": 0, "PNEUMONIA": 1}}
        if num_labels == 2 else {}
    )
    config = ViTConfig(
        image_size=32, patch_size=16, hidden_size=32, num_hidden_layers=1,
        num_attention_heads=4, intermediate_size=64, num_labels=num_labels,
        **labels,
    )
    return ViTForImageClassification(config)


@pytest.mark.unit
def test_pretrained_vit_keeps_backbone_and_replaces_classifier(monkeypatch):
    original = tiny_vit(num_labels=3)
    original_backbone = next(original.vit.parameters()).detach().clone()
    calls = []

    def from_pretrained(checkpoint, **kwargs):
        calls.append((checkpoint, kwargs))
        return original, {"missing_keys": [], "unexpected_keys": [], "mismatched_keys": [], "error_msgs": []}

    monkeypatch.setattr(ViTForImageClassification, "from_pretrained", from_pretrained)
    model = create_vit_classifier(pretrained=True)
    model.eval()
    with torch.no_grad():
        logits = model(torch.zeros(1, 3, 32, 32))

    assert calls == [(VIT_CHECKPOINT, {"revision": VIT_REVISION, "output_loading_info": True})]
    assert torch.equal(next(model.model.vit.parameters()), original_backbone)
    assert model.model.classifier.out_features == 2
    assert model.model.config.id2label == {0: "NORMAL", 1: "PNEUMONIA"}
    assert logits.shape == (1, 2)


@pytest.mark.unit
def test_pretrained_vit_rejects_incomplete_weights(monkeypatch):
    monkeypatch.setattr(
        ViTForImageClassification, "from_pretrained",
        lambda *args, **kwargs: (tiny_vit(3), {"missing_keys": ["vit.embeddings.cls_token"]}),
    )
    with pytest.raises(RuntimeError, match="did not load completely"):
        create_vit_classifier(pretrained=True)


@pytest.mark.unit
def test_pretrained_vit_loads_local_transformers_checkpoint(tmp_path, monkeypatch):
    source = tiny_vit(num_labels=3)
    expected = next(source.vit.parameters()).detach().clone()
    source.save_pretrained(tmp_path)
    monkeypatch.setattr(vit_model, "VIT_CHECKPOINT", str(tmp_path))

    model = create_vit_classifier(pretrained=True)
    checkpoint_path = tmp_path / "fold.pth"
    save_vit_checkpoint(model, checkpoint_path, epoch=1, validation_loss=0.5)
    restored, checkpoint = load_vit_checkpoint(checkpoint_path, torch.device("cpu"))

    assert torch.equal(next(model.model.vit.parameters()), expected)
    assert model.model.classifier.out_features == 2
    assert torch.equal(next(restored.model.vit.parameters()), expected)
    assert checkpoint["epoch"] == 1


@pytest.mark.unit
def test_vit_loader_rejects_non_vit_checkpoint(tmp_path):
    path = tmp_path / "checkpoint.pth"
    torch.save({"model_state_dict": {}}, path)
    with pytest.raises(ValueError, match="Invalid ViT checkpoint"):
        load_vit_checkpoint(path, torch.device("cpu"))


@pytest.mark.unit
def test_unknown_model_is_rejected_before_output_is_created(synthetic_cv_data):
    output = synthetic_cv_data / "results"
    with pytest.raises(ValueError, match="Model must be"):
        train_cv.run_cross_validation(
            synthetic_cv_data, "data/cv_folds_mapped.csv", output, model="unknown"
        )
    assert not output.exists()


@pytest.mark.integration
@pytest.mark.parametrize("weights", ["random", "imagenet"])
def test_synthetic_vit_cross_validation_and_checkpoint_reload(
    synthetic_cv_data, monkeypatch, weights, capsys
):
    requested_weights = []

    def create_model(pretrained):
        requested_weights.append(pretrained)
        return ViTClassifier(tiny_vit())

    monkeypatch.setattr(train_cv, "create_vit_classifier", create_model)
    monkeypatch.setattr(fold_data, "get_vit_train_transforms", lambda: get_vit_train_transforms(32))
    monkeypatch.setattr(
        fold_data, "get_vit_evaluation_transforms", lambda: get_vit_evaluation_transforms(32)
    )
    original_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        output = synthetic_cv_data / "vit_results"
        report = train_cv.run_cross_validation(
            synthetic_cv_data, "data/cv_folds_mapped.csv", output,
            epochs=1, batch_size=2, weights=weights, model="vit",
            show_progress=weights == "random",
        )
        device = torch.device(report["device"])
        restored, checkpoint = load_vit_checkpoint(output / "fold_1.pth", device)
        _, validation = fold_data.create_fold_loaders(
            synthetic_cv_data, "data/cv_folds_mapped.csv", 1, 2, model="vit"
        )
        loss, metrics = train_cv.evaluate_fold(restored, validation, nn.CrossEntropyLoss(), device)
        images, _ = next(iter(validation))
        with torch.no_grad():
            logits = restored(images.to(device))
    finally:
        torch.set_num_threads(original_threads)

    assert report["model"] == "ViT"
    assert requested_weights == [weights == "imagenet"] * 3
    assert report["pretrained_weights"] == (VIT_CHECKPOINT if weights == "imagenet" else None)
    assert report["pretrained_revision"] == (VIT_REVISION if weights == "imagenet" else None)
    assert report["versions"]["transformers"]
    assert "mean=(0.5, 0.5, 0.5)" in report["preprocessing"]["validation"]
    assert [fold["validation_count"] for fold in report["folds"]] == [2, 2, 2]
    assert checkpoint["epoch"] == 1
    assert checkpoint["class_to_index"] == {"NORMAL": 0, "PNEUMONIA": 1}
    assert loss == pytest.approx(report["folds"][0]["validation_loss"])
    assert metrics == pytest.approx(report["folds"][0]["metrics"])
    assert logits.shape == (2, 2)
    assert torch.isfinite(logits).all()
    if weights == "random":
        assert "3/3, epoch 1/1, validation: 9/9 batches" in capsys.readouterr().out
