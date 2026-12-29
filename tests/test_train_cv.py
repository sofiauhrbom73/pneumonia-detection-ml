import json

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src import train_cv


pytestmark = pytest.mark.unit


def test_evaluate_fold_reports_balanced_accuracy_and_class_recalls():
    model = nn.Identity()
    logits = torch.tensor([[2.0, 0.0], [1.0, 0.0], [0.0, 2.0], [2.0, 0.0]])
    labels = torch.tensor([0, 0, 1, 1])
    loader = DataLoader(TensorDataset(logits, labels), batch_size=2)

    _, metrics = train_cv.evaluate_fold(model, loader, nn.CrossEntropyLoss(), torch.device("cpu"))

    assert metrics["balanced_accuracy"] == 0.75
    assert metrics["normal_recall"] == 1.0
    assert metrics["pneumonia_recall"] == 0.5
    assert set(metrics) == set(train_cv.METRIC_NAMES)


def test_progress_reports_approximate_eta_and_completion(monkeypatch, capsys):
    ticks = iter([0.0, 1.0, 31.0, 32.0])
    monkeypatch.setattr(train_cv, "monotonic", lambda: next(ticks))
    progress = train_cv._CVProgress(3)

    progress.update("training")
    progress.update("validation")
    progress.update("validation")

    lines = capsys.readouterr().out.splitlines()
    assert "0/3 batches" in lines[0]
    assert "1/3 batches" in lines[1] and "estimating" in lines[1]
    assert "2/3 batches" in lines[2] and "00:00:15" in lines[2]
    assert "3/3 batches" in lines[3] and "00:00:00" in lines[3]


def test_progress_counts_training_and_validation_without_changing_results(
    synthetic_cv_data, monkeypatch, capsys
):
    monkeypatch.setattr(
        train_cv, "create_densenet121",
        lambda pretrained: nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2)),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    plain = train_cv.run_cross_validation(
        synthetic_cv_data, "data/cv_folds_mapped.csv", "plain",
        epochs=1, batch_size=2, weights="random",
    )
    assert "0/9 batches" not in capsys.readouterr().out
    with_progress = train_cv.run_cross_validation(
        synthetic_cv_data, "data/cv_folds_mapped.csv", "progress",
        epochs=1, batch_size=2, weights="random", show_progress=True,
    )

    output = capsys.readouterr().out
    assert "0/9 batches" in output
    assert "1/9 batches" in output
    assert "3/3, epoch 1/1, validation: 9/9 batches" in output
    assert with_progress == plain


def test_cross_validation_trains_fresh_models_and_saves_final_epochs(
    synthetic_cv_data, monkeypatch
):
    initial_states = []
    requested_weights = []

    def create_model(pretrained=False):
        model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2))
        initial_states.append(model[-1].weight.detach().clone())
        requested_weights.append(pretrained)
        return model

    monkeypatch.setattr(train_cv, "create_densenet121", create_model)
    output = synthetic_cv_data / "results"
    report = train_cv.run_cross_validation(
        synthetic_cv_data, "data/cv_folds_mapped.csv", output, epochs=2, batch_size=2
    )

    assert requested_weights == [True, True, True]
    assert all(torch.equal(initial_states[0], state) for state in initial_states[1:])
    assert report["pretrained_weights"] == "DenseNet121_Weights.IMAGENET1K_V1"
    assert report["checkpoint_selection"] == "final epoch"
    assert [fold["selected_epoch"] for fold in report["folds"]] == [2, 2, 2]
    assert [fold["validation_count"] for fold in report["folds"]] == [2, 2, 2]
    assert [fold["training_count"] for fold in report["folds"]] == [4, 4, 4]
    for fold in report["folds"]:
        checkpoint = torch.load(output / fold["checkpoint"], map_location="cpu")
        assert checkpoint["epoch"] == 2
        assert checkpoint["validation_loss"] == fold["validation_loss"]
        assert [epoch["epoch"] for epoch in fold["history"]] == [1, 2]
        assert fold["history"][-1]["metrics"] == fold["metrics"]
    for metric in train_cv.METRIC_NAMES:
        values = [fold["metrics"][metric] for fold in report["folds"]]
        mean = sum(values) / len(values)
        std = (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5
        assert report["summary"][metric]["mean"] == pytest.approx(mean)
        assert report["summary"][metric]["population_std"] == pytest.approx(std)
    assert json.loads((output / "results.json").read_text(encoding="utf-8")) == report


def test_cross_validation_uses_final_epoch_even_if_earlier_score_is_higher(
    synthetic_cv_data, monkeypatch
):
    monkeypatch.setattr(
        train_cv, "create_densenet121",
        lambda pretrained: nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2)),
    )
    monkeypatch.setattr(train_cv, "train_epoch", lambda *args: 1.0)
    scores = iter([0.9, 0.2] * 3)

    def evaluate(*args):
        score = next(scores)
        return 1.0, {name: score for name in train_cv.METRIC_NAMES}

    monkeypatch.setattr(train_cv, "evaluate_fold", evaluate)
    report = train_cv.run_cross_validation(
        synthetic_cv_data, "data/cv_folds_mapped.csv", "results",
        epochs=2, batch_size=2, weights="random",
    )
    assert [fold["metrics"]["balanced_accuracy"] for fold in report["folds"]] == [0.2] * 3
    assert [fold["selected_epoch"] for fold in report["folds"]] == [2] * 3
    assert report["pretrained_weights"] is None


def test_cross_validation_does_not_overwrite_existing_output(synthetic_cv_data):
    output = synthetic_cv_data / "results"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("unchanged", encoding="utf-8")
    with pytest.raises(FileExistsError):
        train_cv.run_cross_validation(
            synthetic_cv_data, "data/cv_folds_mapped.csv", output, epochs=1, batch_size=2
        )
    assert marker.read_text(encoding="utf-8") == "unchanged"


def test_cross_validation_rejects_bad_folds_before_writing(synthetic_cv_data):
    fold_file = synthetic_cv_data / "data" / "cv_folds_mapped.csv"
    lines = fold_file.read_text(encoding="utf-8").splitlines()
    fold_file.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    output = synthetic_cv_data / "results"
    with pytest.raises(ValueError, match="missing 1"):
        train_cv.run_cross_validation(synthetic_cv_data, fold_file, output, epochs=1)
    assert not output.exists()


def test_cross_validation_rejects_fold_file_changed_during_preparation(
    synthetic_cv_data, monkeypatch
):
    fold_file = synthetic_cv_data / "data" / "cv_folds_mapped.csv"
    original = train_cv.create_fold_loaders

    def change_after_loading(root, path, fold, batch_size, shuffle_seed):
        loaders = original(root, path, fold, batch_size, shuffle_seed)
        if fold == 3:
            with fold_file.open("a", encoding="utf-8") as file:
                file.write("\n")
        return loaders

    monkeypatch.setattr(train_cv, "create_fold_loaders", change_after_loading)
    with pytest.raises(ValueError, match="changed while preparing"):
        train_cv.run_cross_validation(synthetic_cv_data, fold_file, "results", epochs=1)
    assert not (synthetic_cv_data / "results").exists()
