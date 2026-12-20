import csv
from pathlib import Path

import pandas as pd
import pytest


@pytest.mark.integration
def test_split_manifest_can_be_loaded_for_pipeline(tmp_path):
    manifest_path = tmp_path / "splits.csv"

    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image_path", "label", "split"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_path": "data/chest_xray/train/NORMAL/test.jpeg",
                "label": "NORMAL",
                "split": "train",
            }
        )

    manifest = pd.read_csv(manifest_path)
    cleaned_manifest = (
        manifest.dropna(subset=["image_path", "label", "split"])
        .drop_duplicates(subset=["image_path"])
        .reset_index(drop=True)
    )

    assert cleaned_manifest.shape == (1, 3)
    assert cleaned_manifest.loc[0, "label"] == "NORMAL"


@pytest.mark.integration
def test_real_local_dataset_can_be_used_for_validation():
    project_root = Path(__file__).resolve().parents[1]
    dataset_root = project_root / "data" / "chest_xray"

    if not dataset_root.is_dir():
        pytest.skip("Real chest X-ray dataset is not available locally")

    image_extensions = {".jpg", ".jpeg", ".png"}
    image_count = sum(
        1
        for path in dataset_root.rglob("*")
        if path.is_file() and path.suffix.lower() in image_extensions
    )

    assert image_count > 0


@pytest.mark.integration
def test_real_dataset_matches_common_split_structure():
    project_root = Path(__file__).resolve().parents[1]
    dataset_root = project_root / "data" / "chest_xray"
    split_names = ("train", "val", "test")
    class_names = ("NORMAL", "PNEUMONIA")

    if not dataset_root.is_dir():
        pytest.skip("Real chest X-ray dataset is not available locally")

    for split_name in split_names:
        for class_name in class_names:
            category = dataset_root / split_name / class_name
            if category.is_dir():
                continue

            nested_category = dataset_root / "chest_xray" / split_name / class_name
            assert nested_category.is_dir(), (
                f"Missing local dataset category: {category}"
            )
