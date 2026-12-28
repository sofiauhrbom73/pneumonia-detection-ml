import csv

import numpy as np
import pytest
from PIL import Image

import src.audit_near_duplicates as audit
from src.audit_near_duplicates import (
    ImageFingerprint,
    compare_splits,
    load_fingerprints,
    thumbnail_difference,
    visual_fingerprint,
)


pytestmark = pytest.mark.unit


def test_visual_fingerprint_is_stable_for_brightness_shift():
    first = Image.new("L", (9, 8))
    first.putdata([column * 10 for _ in range(8) for column in range(9)])
    second = Image.new("L", (9, 8))
    second.putdata([column * 10 + 5 for _ in range(8) for column in range(9)])

    assert visual_fingerprint(first) == visual_fingerprint(second)


def test_compare_splits_filters_by_distance_split_and_content():
    thumbnail = np.zeros((64, 64), dtype=np.uint8)
    images = [
        ImageFingerprint("train", "NORMAL", "train.png", b"a", 0, thumbnail),
        ImageFingerprint("train", "NORMAL", "same-split.png", b"b", 0, thumbnail),
        ImageFingerprint("val", "NORMAL", "near.png", b"c", 3, thumbnail),
        ImageFingerprint("test", "NORMAL", "far.png", b"d", 7, thumbnail),
        ImageFingerprint("test", "NORMAL", "same-content.png", b"a", 0, thumbnail),
    ]

    results = list(compare_splits(images, max_distance=2))
    pairs = {(left.image_path, right.image_path): distance for left, right, distance in results}

    assert pairs[("train.png", "near.png")] == 2
    assert ("same-content.png", "train.png") not in pairs
    assert ("same-split.png", "train.png") not in pairs
    assert ("far.png", "train.png") not in pairs


def test_thumbnail_difference_uses_unsigned_pixel_values_safely():
    dark = ImageFingerprint("train", "NORMAL", "dark", b"a", 0, np.zeros((64, 64), dtype=np.uint8))
    light = ImageFingerprint("val", "NORMAL", "light", b"b", 0, np.full((64, 64), 255, dtype=np.uint8))

    assert thumbnail_difference(dark, light) == 255.0
    assert thumbnail_difference(light, dark) == 255.0


def test_main_ranks_candidates_without_hiding_total(monkeypatch, capsys):
    images = [
        ImageFingerprint("train", "NORMAL", "train", b"a", 0, np.zeros((64, 64), dtype=np.uint8)),
        ImageFingerprint("val", "NORMAL", "val", b"b", 0, np.ones((64, 64), dtype=np.uint8)),
        ImageFingerprint("test", "NORMAL", "test", b"c", 0, np.full((64, 64), 200, dtype=np.uint8)),
    ]
    monkeypatch.setattr(audit, "load_fingerprints", lambda root: images)
    monkeypatch.setattr("sys.argv", ["audit_near_duplicates", "--top", "1"])

    assert audit.main() == 0

    output = capsys.readouterr().out
    assert "Candidate cross-split pairs with different file-content hashes: 3" in output
    assert "grayscale difference 1.00/255" in output
    assert "train [NORMAL] train <-> val [NORMAL] val" in output
    assert "test [NORMAL] test" not in output


def test_main_reports_read_errors(monkeypatch, capsys):
    def fail(root):
        raise FileNotFoundError("missing image")

    monkeypatch.setattr(audit, "load_fingerprints", fail)
    monkeypatch.setattr("sys.argv", ["audit_near_duplicates"])

    assert audit.main() == 1
    assert "missing image" in capsys.readouterr().err


def test_main_details_lists_every_candidate(monkeypatch, capsys):
    thumbnail = np.zeros((64, 64), dtype=np.uint8)
    images = [
        ImageFingerprint("train", "NORMAL", "train", b"a", 0, thumbnail),
        ImageFingerprint("val", "NORMAL", "val", b"b", 0, thumbnail),
        ImageFingerprint("test", "NORMAL", "test", b"c", 0, thumbnail),
    ]
    monkeypatch.setattr(audit, "load_fingerprints", lambda root: images)
    monkeypatch.setattr("sys.argv", ["audit_near_duplicates", "--details"])

    assert audit.main() == 0

    output = capsys.readouterr().out
    assert output.count("grayscale difference 0.00/255:") == 3
    assert "Candidate cross-split pairs with different file-content hashes: 3" in output


@pytest.mark.parametrize("distance", [-1, 65])
def test_compare_splits_rejects_invalid_distance(distance):
    with pytest.raises(ValueError, match="between 0 and 64"):
        list(compare_splits([], distance))


def test_load_fingerprints_reads_manifest_without_changes(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    Image.new("L", (9, 8), color=32).save(data / "image.png")
    manifest_path = data / "splits.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as manifest:
        writer = csv.DictWriter(manifest, fieldnames=["image_path", "label", "split"])
        writer.writeheader()
        writer.writerow({"image_path": "data/image.png", "label": "NORMAL", "split": "validation"})
    before = manifest_path.read_bytes()
    image_before = (data / "image.png").read_bytes()

    fingerprints = load_fingerprints(tmp_path)

    assert len(fingerprints) == 1
    assert fingerprints[0].split == "val"
    assert fingerprints[0].image_path == "data/image.png"
    assert manifest_path.read_bytes() == before
    assert (data / "image.png").read_bytes() == image_before


def test_screen_finds_reencoded_image_across_splits(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    image = Image.new("L", (9, 8))
    image.putdata([column * 10 for _ in range(8) for column in range(9)])
    image.save(data / "first.png")
    image.save(data / "second.bmp")
    with (data / "splits.csv").open("w", encoding="utf-8", newline="") as manifest:
        writer = csv.DictWriter(manifest, fieldnames=["image_path", "label", "split"])
        writer.writeheader()
        writer.writerow({"image_path": "data/first.png", "label": "NORMAL", "split": "train"})
        writer.writerow({"image_path": "data/second.bmp", "label": "NORMAL", "split": "test"})

    fingerprints = load_fingerprints(tmp_path)
    candidates = list(compare_splits(fingerprints, max_distance=0))

    assert len(candidates) == 1
    assert candidates[0][2] == 0
    assert thumbnail_difference(*candidates[0][:2]) == 0.0


def test_load_fingerprints_reports_unreadable_images(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "bad.png").write_bytes(b"not an image")
    with (data / "splits.csv").open("w", encoding="utf-8", newline="") as manifest:
        writer = csv.DictWriter(manifest, fieldnames=["image_path", "label", "split"])
        writer.writeheader()
        writer.writerow({"image_path": "data/bad.png", "label": "NORMAL", "split": "train"})

    with pytest.raises(ValueError, match="Could not read image data/bad.png"):
        load_fingerprints(tmp_path)


def fold_test_images():
    thumbnail = np.zeros((64, 64), dtype=np.uint8)
    return [
        ImageFingerprint("train", "NORMAL", "a", b"a", 0, thumbnail),
        ImageFingerprint("train", "NORMAL", "b", b"b", 0, thumbnail),
        ImageFingerprint("val", "NORMAL", "c", b"c", 0, thumbnail),
        ImageFingerprint("val", "NORMAL", "d", b"d", 0, thumbnail),
        ImageFingerprint("test", "NORMAL", "test", b"e", 0, thumbnail),
    ]


def write_folds(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image_path", "label", "fold"])
        writer.writeheader()
        writer.writerows(rows)


def valid_fold_rows():
    return [
        {"image_path": "a", "label": "NORMAL", "fold": "1"},
        {"image_path": "b", "label": "NORMAL", "fold": "2"},
        {"image_path": "c", "label": "NORMAL", "fold": "3"},
        {"image_path": "d", "label": "NORMAL", "fold": "1"},
    ]


def test_fold_screen_compares_new_folds_and_preserves_input(tmp_path):
    folds_path = tmp_path / "cv_folds.csv"
    write_folds(folds_path, valid_fold_rows())
    before = folds_path.read_bytes()
    images = fold_test_images()

    folded = audit.apply_fold_assignments(images, folds_path)
    pairs = {
        frozenset((left.image_path, right.image_path))
        for left, right, _ in compare_splits(folded, max_distance=0)
    }

    assert frozenset(("a", "b")) in pairs  # Same original split, different folds.
    assert frozenset(("a", "d")) not in pairs  # Different original splits, same fold.
    assert frozenset(("a", "test")) in pairs
    assert images[0].split == "train"
    assert folds_path.read_bytes() == before


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (valid_fold_rows()[:-1], "missing 1"),
        (valid_fold_rows() + [valid_fold_rows()[0]], "Duplicate image"),
        (valid_fold_rows() + [{"image_path": "test", "label": "NORMAL", "fold": "1"}], "outside train/validation"),
        ([{**valid_fold_rows()[0], "label": "PNEUMONIA"}] + valid_fold_rows()[1:], "label does not match"),
        ([{**valid_fold_rows()[0], "fold": "4"}] + valid_fold_rows()[1:], "Invalid fold"),
        ([{**valid_fold_rows()[2], "fold": "1"}] + valid_fold_rows()[:2] + valid_fold_rows()[3:], "every expected fold"),
    ],
)
def test_fold_screen_rejects_invalid_assignments(tmp_path, rows, message):
    folds_path = tmp_path / "cv_folds.csv"
    write_folds(folds_path, rows)

    with pytest.raises(ValueError, match=message):
        audit.apply_fold_assignments(fold_test_images(), folds_path)


def test_main_fold_option_reports_fold_pairs(tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    data.mkdir()
    write_folds(data / "cv_folds.csv", valid_fold_rows())
    monkeypatch.setattr(audit, "__file__", str(tmp_path / "src" / "audit_near_duplicates.py"))
    monkeypatch.setattr(audit, "load_fingerprints", lambda root: fold_test_images())
    monkeypatch.setattr("sys.argv", ["audit_near_duplicates", "--folds", "--top", "0"])

    assert audit.main() == 0
    output = capsys.readouterr().out
    assert "Comparison: provisional validation folds and the unchanged test set" in output
    assert "Exact-content groups crossing these boundaries: 0" in output
    assert "fold-1 + fold-2: 2 pairs" in output
    assert "fold-1 + test: 2 pairs" in output


def test_main_fold_option_reports_exact_matches_separately(tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    data.mkdir()
    write_folds(data / "cv_folds.csv", valid_fold_rows())
    images = fold_test_images()
    images[1] = audit.replace(images[1], content_hash=images[0].content_hash)
    monkeypatch.setattr(audit, "__file__", str(tmp_path / "src" / "audit_near_duplicates.py"))
    monkeypatch.setattr(audit, "load_fingerprints", lambda root: images)
    monkeypatch.setattr("sys.argv", ["audit_near_duplicates", "--folds", "--top", "0"])

    assert audit.main() == 0
    assert "Exact-content groups crossing these boundaries: 1" in capsys.readouterr().out


def test_main_fold_option_uses_explicit_fold_file(tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    data.mkdir()
    mapped = data / "cv_folds_mapped.csv"
    write_folds(mapped, valid_fold_rows())
    monkeypatch.setattr(audit, "__file__", str(tmp_path / "src" / "audit_near_duplicates.py"))
    monkeypatch.setattr(audit, "load_fingerprints", lambda root: fold_test_images())
    monkeypatch.setattr(
        "sys.argv", ["audit_near_duplicates", "--folds", "--fold-file", str(mapped), "--top", "0"]
    )

    assert audit.main() == 0
    assert "fold-1 + fold-2: 2 pairs" in capsys.readouterr().out


def test_main_rejects_fold_file_without_folds(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["audit_near_duplicates", "--fold-file", "mapped.csv"])

    with pytest.raises(SystemExit) as error:
        audit.main()

    assert error.value.code == 2
    assert "--fold-file requires --folds" in capsys.readouterr().err
