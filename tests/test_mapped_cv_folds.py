import csv
import hashlib
from pathlib import Path

import pytest
from PIL import Image

from src import create_cv_folds as folds


pytestmark = pytest.mark.unit


def write_mapped_dataset(root, monkeypatch):
    examples = [
        ("train", "NORMAL", "n1.png", 10, "a", "exact_pixels", "train"),
        ("train", "NORMAL", "n2.png", 20, "a", "exact_pixels", "val"),
        ("train", "NORMAL", "n3.png", 20, "b", "exact_pixels", "train"),
        ("train", "NORMAL", "n4.png", 30, "c", "exact_pixels", "train"),
        ("train", "NORMAL", "n5.png", 40, "d", "exact_pixels", "train"),
        ("train", "PNEUMONIA", "p1.png", 50, "e", "exact_pixels", "train"),
        ("train", "PNEUMONIA", "p2.png", 60, "f", "exact_pixels", "val"),
        ("train", "PNEUMONIA", "p3.png", 70, "g", "exact_pixels", "train"),
        ("test", "NORMAL", "t1.png", 80, "test-id", "exact_pixels", "test"),
        ("test", "NORMAL", "t2.png", 90, "", "unmatched", "test"),
    ]
    manifest = []
    mapping = []
    for folder, label, name, pixel, identifier, match, split in examples:
        relative = Path(folder) / label / name
        image_path = root / "data" / "chest_xray" / relative
        image_path.parent.mkdir(parents=True, exist_ok=True)
        if name == "n3.png":
            Image.new("L", (3, 3), pixel).save(image_path, compress_level=0)
        else:
            Image.new("L", (3, 3), pixel).save(image_path)
        digest = hashlib.md5(bytes([pixel]) * 9 + b"3x3", usedforsecurity=False).hexdigest()
        manifest.append({
            "image_path": (Path("data") / "chest_xray" / relative).as_posix(),
            "label": label,
            "split": split,
        })
        mapping.append({
            "kaggle_image": relative.as_posix(),
            "kaggle_split": folder,
            "label": label,
            "patient_id": identifier,
            "match": match,
            "md5_pixels": digest,
            "width": "3",
            "height": "3",
        })

    manifest_path = root / "data" / "splits.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image_path", "label", "split"])
        writer.writeheader()
        writer.writerows(manifest)
    mapping_path = root / "data" / "mapping.csv"
    write_mapping(mapping_path, mapping, monkeypatch)
    return manifest_path, mapping_path, mapping


def write_mapping(path, rows, monkeypatch):
    fields = ["kaggle_image", "kaggle_split", "label", "patient_id", "match", "md5_pixels", "width", "height"]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(folds, "MAPPING_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())


def test_mapped_folds_keep_linked_images_together_and_exclude_test(tmp_path, monkeypatch):
    manifest, mapping, _ = write_mapped_dataset(tmp_path, monkeypatch)
    manifest_before = manifest.read_bytes()
    mapping_before = mapping.read_bytes()

    result, unmatched = folds.create_mapped_folds(tmp_path, mapping)

    assert unmatched == 1
    assert len(result) == 8
    images = tmp_path / "data" / "chest_xray" / "train" / "NORMAL"
    assert (images / "n2.png").read_bytes() != (images / "n3.png").read_bytes()
    linked = [row for row in result if row["image_path"].endswith(("n1.png", "n2.png", "n3.png"))]
    assert len({row["fold"] for row in linked}) == 1
    assert len({row["group_id"] for row in linked}) == 1
    assert all("/test/" not in row["image_path"] for row in result)
    assert {row["fold"] for row in result} == {1, 2, 3}
    assert (result, unmatched) == folds.create_mapped_folds(tmp_path, mapping)
    assert manifest.read_bytes() == manifest_before
    assert mapping.read_bytes() == mapping_before


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("unmatched_training", "no usable mapped identifier"),
        ("cross_test", "crosses the test boundary"),
        ("label", "split or label does not match"),
        ("missing", "No mapping record"),
        ("duplicate", "Duplicate mapping path"),
    ],
)
def test_mapped_folds_reject_invalid_or_unsafe_mapping(tmp_path, monkeypatch, change, error):
    _, mapping_path, rows = write_mapped_dataset(tmp_path, monkeypatch)
    if change == "unmatched_training":
        rows[0]["match"] = "unmatched"
        rows[0]["patient_id"] = ""
    elif change == "cross_test":
        rows[-2]["patient_id"] = rows[0]["patient_id"]
    elif change == "label":
        rows[0]["label"] = "PNEUMONIA"
    elif change == "missing":
        rows.pop(0)
    else:
        rows.append(rows[0].copy())
    write_mapping(mapping_path, rows, monkeypatch)

    with pytest.raises(ValueError, match=error):
        folds.create_mapped_folds(tmp_path, mapping_path)


def test_mapped_folds_reject_changed_mapping_or_local_pixels(tmp_path, monkeypatch):
    _, mapping, _ = write_mapped_dataset(tmp_path, monkeypatch)
    monkeypatch.setattr(folds, "MAPPING_SHA256", "incorrect")
    with pytest.raises(ValueError, match="checksum"):
        folds.create_mapped_folds(tmp_path, mapping)

    monkeypatch.setattr(folds, "MAPPING_SHA256", hashlib.sha256(mapping.read_bytes()).hexdigest())
    Image.new("L", (3, 3), 99).save(tmp_path / "data" / "chest_xray" / "train" / "NORMAL" / "n1.png")
    with pytest.raises(ValueError, match="pixels do not match"):
        folds.create_mapped_folds(tmp_path, mapping)


def test_mapped_folds_reject_identical_pixels_crossing_test_boundary(tmp_path, monkeypatch):
    _, mapping, rows = write_mapped_dataset(tmp_path, monkeypatch)
    test_image = tmp_path / "data" / "chest_xray" / "test" / "NORMAL" / "t1.png"
    Image.new("L", (3, 3), 10).save(test_image, compress_level=0)
    rows[-2]["md5_pixels"] = rows[0]["md5_pixels"]
    write_mapping(mapping, rows, monkeypatch)

    with pytest.raises(ValueError, match="crosses the test boundary"):
        folds.create_mapped_folds(tmp_path, mapping)


def test_mapped_folds_reject_identical_pixels_with_conflicting_labels(tmp_path, monkeypatch):
    _, mapping, rows = write_mapped_dataset(tmp_path, monkeypatch)
    image = tmp_path / "data" / "chest_xray" / "train" / "PNEUMONIA" / "p1.png"
    Image.new("L", (3, 3), 10).save(image, compress_level=0)
    rows[5]["md5_pixels"] = rows[0]["md5_pixels"]
    write_mapping(mapping, rows, monkeypatch)

    with pytest.raises(ValueError, match="grayscale images have conflicting labels"):
        folds.create_mapped_folds(tmp_path, mapping)


def test_mapped_cli_creates_separate_file_and_refuses_overwrite(tmp_path, monkeypatch, capsys):
    manifest, mapping, _ = write_mapped_dataset(tmp_path, monkeypatch)
    old_folds = tmp_path / "data" / "cv_folds.csv"
    old_folds.write_bytes(b"existing folds")
    monkeypatch.setattr(folds, "__file__", str(tmp_path / "src" / "create_cv_folds.py"))
    monkeypatch.setattr("sys.argv", ["create_cv_folds", "--mapping", str(mapping)])

    assert folds.main() == 0
    result = tmp_path / "data" / "cv_folds_mapped.csv"
    original = result.read_bytes()
    assert "Test images without mapped identifiers: 1" in capsys.readouterr().out
    assert old_folds.read_bytes() == b"existing folds"

    assert folds.main() == 1
    assert result.read_bytes() == original
    assert manifest.is_file()
    assert "Fold creation error:" in capsys.readouterr().err
