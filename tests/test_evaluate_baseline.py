import csv

import pytest

from src import evaluate_baseline as baseline
from src.evaluate_baseline import evaluate_baseline


pytestmark = pytest.mark.unit


def write_baseline_data(root):
    data = root / "data"
    data.mkdir()
    manifest_rows = []
    fold_rows = []
    fold_labels = {
        1: ["NORMAL"] * 5 + ["PNEUMONIA"],
        2: ["NORMAL"] + ["PNEUMONIA"] * 3,
        3: ["NORMAL"] + ["PNEUMONIA"] * 3,
    }
    for fold, labels in fold_labels.items():
        for index, label in enumerate(labels):
            name = f"f{fold}_{index}.jpeg"
            (data / name).write_bytes(b"fixture")
            path = f"data/{name}"
            manifest_rows.append(
                {"image_path": path, "label": label, "split": "train" if fold != 2 else "val"}
            )
            fold_rows.append({"image_path": path, "label": label, "fold": fold})
    for index in range(10):
        name = f"test_{index}.jpeg"
        (data / name).write_bytes(b"fixture")
        manifest_rows.append(
            {"image_path": f"data/{name}", "label": "NORMAL", "split": "test"}
        )
    for filename, rows, columns in (
        ("splits.csv", manifest_rows, ["image_path", "label", "split"]),
        ("cv_folds.csv", fold_rows, ["image_path", "label", "fold"]),
    ):
        with (data / filename).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)


def test_baseline_uses_only_each_fold_training_labels(tmp_path):
    write_baseline_data(tmp_path)
    before_manifest = (tmp_path / "data" / "splits.csv").read_bytes()
    before_folds = (tmp_path / "data" / "cv_folds.csv").read_bytes()

    results = evaluate_baseline(tmp_path)

    assert [result["predicted_class"] for result in results] == [
        "PNEUMONIA", "NORMAL", "NORMAL"
    ]
    assert [result["validation_count"] for result in results] == [6, 4, 4]
    assert all(result["balanced_accuracy"] == 0.5 for result in results)
    assert all(result["roc_auc"] == 0.5 for result in results)
    assert results[0]["accuracy"] == pytest.approx(1 / 6)
    assert results[0]["pneumonia_recall"] == 1
    assert results[0]["normal_recall"] == 0
    assert results[1]["pneumonia_recall"] == 0
    assert results[1]["normal_recall"] == 1
    assert (tmp_path / "data" / "splits.csv").read_bytes() == before_manifest
    assert (tmp_path / "data" / "cv_folds.csv").read_bytes() == before_folds


def test_baseline_rejects_missing_fold_assignment(tmp_path):
    write_baseline_data(tmp_path)
    folds = tmp_path / "data" / "cv_folds.csv"
    with folds.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    with folds.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image_path", "label", "fold"])
        writer.writeheader()
        writer.writerows(rows[:-1])

    with pytest.raises(ValueError, match="missing 1"):
        evaluate_baseline(tmp_path)


def test_baseline_rejects_validation_fold_with_only_one_class(tmp_path):
    write_baseline_data(tmp_path)
    folds = tmp_path / "data" / "cv_folds.csv"
    with folds.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        if row["image_path"] == "data/f1_5.jpeg":
            row["fold"] = "2"
    with folds.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image_path", "label", "fold"])
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="both classes"):
        evaluate_baseline(tmp_path)


def test_baseline_cli_reports_missing_folds(tmp_path, monkeypatch, capsys):
    write_baseline_data(tmp_path)
    (tmp_path / "data" / "cv_folds.csv").unlink()
    monkeypatch.setattr(baseline, "__file__", str(tmp_path / "src" / "evaluate_baseline.py"))
    monkeypatch.setattr("sys.argv", ["evaluate_baseline"])

    assert baseline.main() == 1
    assert "Baseline error:" in capsys.readouterr().err


def test_baseline_cli_uses_explicit_fold_file(tmp_path, monkeypatch, capsys):
    write_baseline_data(tmp_path)
    original = tmp_path / "data" / "cv_folds.csv"
    mapped = tmp_path / "data" / "cv_folds_mapped.csv"
    original.rename(mapped)
    monkeypatch.setattr(baseline, "__file__", str(tmp_path / "src" / "evaluate_baseline.py"))
    monkeypatch.setattr("sys.argv", ["evaluate_baseline", "--fold-file", str(mapped)])

    assert baseline.main() == 0
    assert "Fold 1: train 8, validation 6, predicts PNEUMONIA" in capsys.readouterr().out
