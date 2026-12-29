import csv

import pytest
from PIL import Image


@pytest.fixture
def synthetic_cv_data(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    manifest = []
    folds = []
    for fold in (1, 2, 3):
        for label in ("NORMAL", "PNEUMONIA"):
            path = f"data/f{fold}_{label}.png"
            Image.new("L", (32, 32), color=fold * 40).save(tmp_path / path)
            manifest.append({"image_path": path, "label": label, "split": "train"})
            folds.append({"image_path": path, "label": label, "fold": fold, "group_id": path})
    (data / "test.png").write_bytes(b"held-out image is never decoded")
    manifest.append({"image_path": "data/test.png", "label": "NORMAL", "split": "test"})
    for name, rows, columns in (
        ("splits.csv", manifest, ["image_path", "label", "split"]),
        ("cv_folds_mapped.csv", folds, ["image_path", "label", "fold", "group_id"]),
    ):
        with (data / name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    return tmp_path
