import csv

import pytest

from src.audit_splits import audit_splits, print_groups


pytestmark = pytest.mark.unit


def write_manifest(root, rows):
    data = root / "data"
    data.mkdir(exist_ok=True)
    with (data / "splits.csv").open("w", encoding="utf-8", newline="") as manifest:
        writer = csv.DictWriter(manifest, fieldnames=["image_path", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)


def test_audit_reports_cross_split_content_and_filename_groups(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "person1_virus_1.jpeg").write_bytes(b"virus1")
    (images / "person1_virus_2.jpeg").write_bytes(b"virus2")
    (images / "person1_bacteria_3.jpeg").write_bytes(b"different")
    (images / "other.jpeg").write_bytes(b"other")
    (images / "normal1.jpeg").write_bytes(b"same")
    (images / "normal2.jpeg").write_bytes(b"same")
    rows = [
        {"image_path": "images/person1_virus_1.jpeg", "label": "PNEUMONIA", "split": "train"},
        {"image_path": "images/person1_virus_2.jpeg", "label": "PNEUMONIA", "split": "validation"},
        {"image_path": "images/person1_bacteria_3.jpeg", "label": "PNEUMONIA", "split": "test"},
        {"image_path": "images/other.jpeg", "label": "PNEUMONIA", "split": "train"},
        {"image_path": "images/normal1.jpeg", "label": "NORMAL", "split": "train"},
        {"image_path": "images/normal2.jpeg", "label": "NORMAL", "split": "test"},
    ]
    write_manifest(tmp_path, rows)
    manifest_before = (tmp_path / "data" / "splits.csv").read_bytes()

    total, pneumonia, unmatched, duplicates, keys = audit_splits(tmp_path)

    assert (total, pneumonia, unmatched) == (6, 4, 1)
    assert len(duplicates) == 1
    assert next(iter(duplicates.values())) == [
        ("test", "images/normal2.jpeg"),
        ("train", "images/normal1.jpeg"),
    ]
    assert keys == {
        "person1_virus": [
            ("train", "images/person1_virus_1.jpeg"),
            ("val", "images/person1_virus_2.jpeg"),
        ]
    }
    assert (tmp_path / "data" / "splits.csv").read_bytes() == manifest_before


def test_group_details_show_each_matching_path(capsys):
    groups = {"person1_virus": [("train", "a.jpeg"), ("val", "b.jpeg")]}

    print_groups("Groups", groups, details=True)

    output = capsys.readouterr().out
    assert "Groups: 1" in output
    assert "train + val: 1 groups" in output
    assert "person1_virus" in output
    assert "train: a.jpeg" in output
    assert "val: b.jpeg" in output


def test_audit_excludes_groups_confined_to_one_split(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "person2_virus_1.jpeg").write_bytes(b"same")
    (images / "person2_virus_2.jpeg").write_bytes(b"same")
    write_manifest(tmp_path, [
        {"image_path": "images/person2_virus_1.jpeg", "label": "PNEUMONIA", "split": "train"},
        {"image_path": "images/person2_virus_2.jpeg", "label": "PNEUMONIA", "split": "train"},
    ])

    _, _, _, duplicates, keys = audit_splits(tmp_path)

    assert duplicates == {}
    assert keys == {}


def test_audit_rejects_repeated_manifest_paths(tmp_path):
    (tmp_path / "image.jpeg").write_bytes(b"image")
    write_manifest(tmp_path, [
        {"image_path": "image.jpeg", "label": "NORMAL", "split": "train"},
        {"image_path": "image.jpeg", "label": "NORMAL", "split": "test"},
    ])

    with pytest.raises(ValueError, match="Duplicate image path"):
        audit_splits(tmp_path)


@pytest.mark.parametrize(
    ("rows", "error", "message"),
    [
        ([{"image_path": "missing.jpeg", "label": "NORMAL", "split": "train"}], FileNotFoundError, "missing"),
        ([{"image_path": "missing.jpeg", "label": "OTHER", "split": "train"}], ValueError, "Invalid label"),
        ([{"image_path": "", "label": "NORMAL", "split": "train"}], ValueError, "Missing or extra fields"),
    ],
)
def test_audit_rejects_invalid_manifest_rows(tmp_path, rows, error, message):
    write_manifest(tmp_path, rows)
    with pytest.raises(error, match=message):
        audit_splits(tmp_path)
