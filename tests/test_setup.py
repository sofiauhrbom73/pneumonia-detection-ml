import csv
import importlib
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "module_name",
    [
        "torch",
        "torchvision",
        "transformers",
        "pandas",
        "numpy",
        "matplotlib",
        "sklearn",
        "PIL",
        "seaborn",
    ],
)
def test_required_dependencies_can_be_imported(module_name):
    importlib.import_module(module_name)


@pytest.mark.parametrize(
    "directory",
    [
        "data",
        "documents",
        "notebooks",
        "src",
        "models",
    ],
)
def test_required_project_directories_exist(directory):
    assert (PROJECT_ROOT / directory).is_dir()


def test_dataset_splits_csv_has_expected_header():
    splits_file = PROJECT_ROOT / "data" / "splits.csv"

    assert splits_file.is_file()

    with splits_file.open("r", newline="", encoding="utf-8") as file:
        header = next(csv.reader(file))

    assert header == ["image_path", "label", "split"]


@pytest.mark.parametrize("split", ["train", "test", "val"])
@pytest.mark.parametrize("label", ["NORMAL", "PNEUMONIA"])
def test_dataset_category_is_available(split, label):
    category_directory = PROJECT_ROOT / "data" / "chest_xray" / split / label

    if not category_directory.is_dir():
        pytest.skip("Dataset is not downloaded locally")

    images = [
        path
        for path in category_directory.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    assert images
