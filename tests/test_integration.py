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
