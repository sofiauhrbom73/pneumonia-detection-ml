import csv

import pytest

from src import create_cv_folds
from src.create_cv_folds import create_folds


pytestmark = pytest.mark.unit


def write_dataset(root, images):
    data = root / "data"
    data.mkdir()
    rows = []
    for name, label, split, content in images:
        path = data / name
        path.write_bytes(content)
        rows.append({"image_path": f"data/{name}", "label": label, "split": split})
    with (data / "splits.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image_path", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)


def example_images():
    return [
        ("normal1.jpeg", "NORMAL", "train", b"normal1"),
        ("normal2.jpeg", "NORMAL", "val", b"normal2"),
        ("normal3.jpeg", "NORMAL", "train", b"normal3"),
        ("person1_virus_1.jpeg", "PNEUMONIA", "train", b"virus1"),
        ("person1_virus_2.jpeg", "PNEUMONIA", "val", b"shared"),
        ("person2_bacteria_1.jpeg", "PNEUMONIA", "train", b"shared"),
        ("person3_virus_1.jpeg", "PNEUMONIA", "train", b"virus3"),
        ("person4_virus_1.jpeg", "PNEUMONIA", "val", b"virus4"),
        ("test.jpeg", "NORMAL", "test", b"test"),
    ]


def test_folds_are_reproducible_group_transitive_matches_and_exclude_test(tmp_path):
    write_dataset(tmp_path, example_images())
    manifest = (tmp_path / "data" / "splits.csv").read_bytes()

    folds = create_folds(tmp_path)

    assert folds == create_folds(tmp_path)
    assert len(folds) == 8
    assert (tmp_path / "data" / "splits.csv").read_bytes() == manifest
    assert all(row["image_path"] != "data/test.jpeg" for row in folds)
    grouped = [row for row in folds if row["image_path"].endswith(
        ("person1_virus_1.jpeg", "person1_virus_2.jpeg", "person2_bacteria_1.jpeg")
    )]
    assert len({row["fold"] for row in grouped}) == 1
    assert len({row["group_id"] for row in grouped}) == 1
    for fold in (1, 2, 3):
        assert {row["label"] for row in folds if row["fold"] == fold} == {
            "NORMAL", "PNEUMONIA"
        }


@pytest.mark.parametrize(
    "test_image",
    [
        ("test.jpeg", "NORMAL", "test", b"normal1"),
        ("person1_virus_9.jpeg", "PNEUMONIA", "test", b"unique"),
    ],
)
def test_folds_reject_groups_crossing_test_boundary(tmp_path, test_image):
    write_dataset(tmp_path, example_images()[:-1] + [test_image])
    with pytest.raises(ValueError, match="crosses the test boundary"):
        create_folds(tmp_path)


def test_folds_reject_conflicting_labels_for_identical_files(tmp_path):
    images = example_images()
    images[0] = ("normal1.jpeg", "NORMAL", "train", b"virus1")
    write_dataset(tmp_path, images)
    with pytest.raises(ValueError, match="conflicting labels"):
        create_folds(tmp_path)


def test_folds_reject_unrecognized_pneumonia_filename(tmp_path):
    images = example_images()
    images[3] = ("unknown.jpeg", "PNEUMONIA", "train", b"virus1")
    write_dataset(tmp_path, images)
    with pytest.raises(ValueError, match="Unrecognized PNEUMONIA filename"):
        create_folds(tmp_path)


def test_main_writes_folds_once_without_overwriting_manifest(tmp_path, monkeypatch, capsys):
    write_dataset(tmp_path, example_images())
    manifest = (tmp_path / "data" / "splits.csv").read_bytes()
    monkeypatch.setattr(create_cv_folds, "__file__", str(tmp_path / "src" / "create_cv_folds.py"))
    monkeypatch.setattr("sys.argv", ["create_cv_folds"])

    assert create_cv_folds.main() == 0
    output = tmp_path / "data" / "cv_folds.csv"
    original = output.read_bytes()
    with output.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 8
    assert (tmp_path / "data" / "splits.csv").read_bytes() == manifest

    assert create_cv_folds.main() == 1
    assert output.read_bytes() == original
    assert "Fold creation error:" in capsys.readouterr().err
