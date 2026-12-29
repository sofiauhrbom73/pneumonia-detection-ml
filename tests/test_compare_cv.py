import csv
import json

import numpy as np
import pytest
import torch

from src import compare_cv


def report(model):
    metrics = {
        "balanced_accuracy": 0.5,
        "accuracy": 0.5,
        "pneumonia_precision": 0.5,
        "pneumonia_recall": 1.0,
        "normal_recall": 0.0,
        "pneumonia_f1": 2 / 3,
        "roc_auc": 0.5,
    }
    return {
        "model": model,
        "fold_file_sha256": "same-folds",
        "manifest_sha256": "same-manifest",
        "folds": [
            {
                "fold": fold,
                "selected_epoch": 1,
                "validation_count": 2,
                "metrics": metrics.copy(),
                "history": [{
                    "epoch": 1,
                    "training_loss": 0.3,
                    "validation_loss": 0.4,
                    "metrics": metrics.copy(),
                }],
            }
            for fold in (1, 2, 3)
        ],
    }


def write_report(directory, model):
    directory.mkdir()
    (directory / "results.json").write_text(json.dumps(report(model)), encoding="utf-8")


def test_report_plots_and_csv_use_saved_fold_values(tmp_path):
    dense, vit, output = (tmp_path / name for name in ("dense", "vit", "output"))
    write_report(dense, "DenseNet121")
    write_report(vit, "ViT")
    output.mkdir()
    reports = compare_cv.read_reports(dense, vit)
    compare_cv.plot_reports(reports, output)
    with (output / "validation_metrics.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    row = next(row for row in rows if row["model"] == "ViT" and row["metric"] == "pneumonia_f1")
    assert float(row["mean"]) == pytest.approx(2 / 3)
    assert float(row["population_std"]) == 0
    for name in ("validation_metrics.png", "validation_folds.png", "validation_loss.png", "validation_history.png"):
        assert (output / name).stat().st_size > 0
    mermaid = (output / "validation_mermaid.md").read_text(encoding="utf-8")
    assert mermaid.count("```mermaid") == 16
    assert 'title "ViT: mean validation metrics"' in mermaid
    assert "bar [0.500000, 0.500000, 0.500000, 1.000000, 0.000000, 0.666667, 0.500000]" in mermaid
    assert "bar [0.300000]\n    line [0.400000]" in mermaid


def test_reports_must_share_saved_folds(tmp_path):
    dense, vit = tmp_path / "dense", tmp_path / "vit"
    write_report(dense, "DenseNet121")
    write_report(vit, "ViT")
    changed = report("ViT")
    changed["fold_file_sha256"] = "different"
    (vit / "results.json").write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="different fold_file_sha256"):
        compare_cv.read_reports(dense, vit)


def test_validation_inference_excludes_held_out_images(synthetic_cv_data, monkeypatch):
    class ConstantModel(torch.nn.Module):
        def forward(self, images):
            return torch.tensor([0.0, 1.0]).repeat(images.shape[0], 1)

    def load_model(path, device):
        return ConstantModel(), {"epoch": 1, "class_to_index": {"NORMAL": 0, "PNEUMONIA": 1}}

    monkeypatch.setattr(compare_cv, "load_vit_checkpoint", load_model)
    labels, predictions, probabilities, matrices = compare_cv.validation_predictions(
        synthetic_cv_data, synthetic_cv_data / "data" / "cv_folds_mapped.csv",
        "ViT", synthetic_cv_data, report("ViT"), torch.device("cpu"), 2,
    )
    assert len(labels) == len(predictions) == len(probabilities) == 6
    assert len(matrices) == 3
    assert np.array_equal(sum(matrices), [[0, 3], [0, 3]])


def test_validation_inference_rejects_mismatched_metrics(synthetic_cv_data, monkeypatch):
    class ConstantModel(torch.nn.Module):
        def forward(self, images):
            return torch.tensor([0.0, 1.0]).repeat(images.shape[0], 1)

    monkeypatch.setattr(
        compare_cv, "load_vit_checkpoint",
        lambda path, device: (ConstantModel(), {"epoch": 1, "class_to_index": {"NORMAL": 0, "PNEUMONIA": 1}}),
    )
    incorrect = report("ViT")
    incorrect["folds"][0]["metrics"]["accuracy"] = 0.9
    with pytest.raises(ValueError, match="accuracy differs"):
        compare_cv.validation_predictions(
            synthetic_cv_data, synthetic_cv_data / "data" / "cv_folds_mapped.csv",
            "ViT", synthetic_cv_data, incorrect, torch.device("cpu"), 2,
        )


def test_pooled_validation_diagrams_are_created(tmp_path):
    matrices = [np.array([[1, 0], [0, 1]])] * 3
    result = ([0, 1] * 3, [0, 1] * 3, [0.2, 0.8] * 3, matrices)
    compare_cv.plot_predictions({"DenseNet121": result, "ViT": result}, tmp_path)
    assert (tmp_path / "validation_confusion_matrices.png").stat().st_size > 0
    assert (tmp_path / "validation_roc.png").stat().st_size > 0
