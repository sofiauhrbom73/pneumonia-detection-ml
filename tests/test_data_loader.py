import pandas as pd

from src.data_loader import load_split_manifest


def test_load_split_manifest_returns_clean_dataframe():
    data = load_split_manifest(".")

    assert list(data.columns) == ["image_path", "label", "split"]
    assert not data.isna().any().any()
    assert set(data["label"]) == {"NORMAL", "PNEUMONIA"}
    assert set(data["split"]).issubset({"train", "val", "test"})
    assert data["image_path"].duplicated().sum() == 0


def test_load_split_manifest_reports_missing_manifest(tmp_path):
    try:
        load_split_manifest(tmp_path)
    except FileNotFoundError as error:
        assert "splits.csv" in str(error)
    else:
        raise AssertionError("Expected FileNotFoundError")
