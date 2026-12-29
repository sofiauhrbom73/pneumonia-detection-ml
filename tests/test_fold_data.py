import csv

import pytest
import torch
from PIL import Image
from torch.utils.data import RandomSampler, SequentialSampler

from src.fold_data import create_fold_loaders


pytestmark = pytest.mark.unit


@pytest.fixture
def fold_data(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    manifest_rows = []
    fold_rows = []
    for fold in (1, 2, 3):
        for label in ("NORMAL", "PNEUMONIA"):
            path = f"data/fold{fold}_{label}.png"
            Image.new("L", (16, 16), color=fold * 40).save(tmp_path / path)
            manifest_rows.append(
                {"image_path": path, "label": label, "split": "val" if fold == 2 else "train"}
            )
            fold_rows.append(
                {"image_path": path, "label": label, "fold": fold, "group_id": path}
            )
    test_path = "data/held_out.png"
    (tmp_path / test_path).write_bytes(b"held-out image is never decoded")
    manifest_rows.append({"image_path": test_path, "label": "NORMAL", "split": "test"})
    for name, rows, columns in (
        ("splits.csv", manifest_rows, ["image_path", "label", "split"]),
        ("cv_folds_mapped.csv", fold_rows, ["image_path", "label", "fold", "group_id"]),
    ):
        with (data / name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    return tmp_path


@pytest.mark.parametrize("fold", [1, 2, 3])
def test_loaders_use_selected_fold_and_exclude_test(fold_data, fold):
    manifest = (fold_data / "data" / "splits.csv").read_bytes()
    folds = (fold_data / "data" / "cv_folds_mapped.csv").read_bytes()
    train, validation = create_fold_loaders(
        fold_data, "data/cv_folds_mapped.csv", validation_fold=fold, batch_size=2
    )

    train_paths = set(train.dataset.data["image_path"])
    validation_paths = set(validation.dataset.data["image_path"])
    expected_validation = {f"data/fold{fold}_{label}.png" for label in ("NORMAL", "PNEUMONIA")}
    assert validation_paths == expected_validation
    assert len(train_paths) == 4
    assert not train_paths & validation_paths
    assert "data/held_out.png" not in train_paths | validation_paths
    assert isinstance(train.sampler, RandomSampler)
    assert isinstance(validation.sampler, SequentialSampler)
    images, labels = next(iter(validation))
    assert images.shape == (2, 3, 224, 224)
    assert set(labels.tolist()) == {0, 1}
    assert torch.equal(validation.dataset[0][0], validation.dataset[0][0])
    assert (fold_data / "data" / "splits.csv").read_bytes() == manifest
    assert (fold_data / "data" / "cv_folds_mapped.csv").read_bytes() == folds


def test_training_shuffle_is_seeded(fold_data):
    first, _ = create_fold_loaders(fold_data, "data/cv_folds_mapped.csv", 1, 2, shuffle_seed=17)
    second, _ = create_fold_loaders(fold_data, "data/cv_folds_mapped.csv", 1, 2, shuffle_seed=17)
    assert list(first.sampler) == list(second.sampler)


def test_vit_loaders_use_saved_folds_and_vit_normalization(fold_data):
    train, validation = create_fold_loaders(
        fold_data, "data/cv_folds_mapped.csv", 2, 2, model="vit"
    )
    train_paths = set(train.dataset.data["image_path"])
    validation_paths = set(validation.dataset.data["image_path"])
    assert validation_paths == {"data/fold2_NORMAL.png", "data/fold2_PNEUMONIA.png"}
    assert not train_paths & validation_paths
    assert "data/held_out.png" not in train_paths | validation_paths

    images, labels = next(iter(validation))
    expected = 2 * (80 / 255) - 1
    assert images.shape == (2, 3, 224, 224)
    assert torch.allclose(images, torch.full_like(images, expected))
    assert set(labels.tolist()) == {0, 1}
    assert torch.equal(validation.dataset[0][0], validation.dataset[0][0])


def test_default_loaders_keep_densenet_normalization(fold_data):
    _, validation = create_fold_loaders(fold_data, "data/cv_folds_mapped.csv", 2, 2)
    images, _ = next(iter(validation))
    expected = torch.tensor([
        (80 / 255 - 0.485) / 0.229,
        (80 / 255 - 0.456) / 0.224,
        (80 / 255 - 0.406) / 0.225,
    ])
    assert torch.allclose(images[0, :, 0, 0], expected)


def test_loaders_reject_unknown_preprocessing_model(fold_data):
    with pytest.raises(ValueError, match="model"):
        create_fold_loaders(fold_data, "data/cv_folds_mapped.csv", 1, 2, model="unknown")


@pytest.mark.parametrize("fold,batch_size", [(0, 2), (4, 2), (True, 2), (1, 0), (1, True)])
def test_loaders_reject_invalid_arguments(fold_data, fold, batch_size):
    with pytest.raises(ValueError):
        create_fold_loaders(fold_data, "data/cv_folds_mapped.csv", fold, batch_size)


def test_loaders_reject_incomplete_fold_file(fold_data):
    path = fold_data / "data" / "cv_folds_mapped.csv"
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image_path", "label", "fold", "group_id"])
        writer.writeheader()
        writer.writerows(rows[:-1])

    with pytest.raises(ValueError, match="missing 1"):
        create_fold_loaders(fold_data, path, 1, 2)


def test_loaders_reject_group_crossing_folds(fold_data):
    path = fold_data / "data" / "cv_folds_mapped.csv"
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    rows[2]["group_id"] = rows[0]["group_id"]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image_path", "label", "fold", "group_id"])
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="crosses folds"):
        create_fold_loaders(fold_data, path, 1, 2)


def test_loaders_reject_fold_missing_a_class(fold_data):
    path = fold_data / "data" / "cv_folds_mapped.csv"
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    rows[1]["fold"] = 2
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["image_path", "label", "fold", "group_id"])
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="must contain both classes"):
        create_fold_loaders(fold_data, path, 1, 2)


def test_loaders_reject_missing_manifest_image(fold_data):
    (fold_data / "data" / "fold1_NORMAL.png").unlink()
    with pytest.raises(FileNotFoundError, match="Image file missing"):
        create_fold_loaders(fold_data, "data/cv_folds_mapped.csv", 1, 2)
