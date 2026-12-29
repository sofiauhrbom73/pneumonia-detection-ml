import csv
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .audit_splits import read_manifest_rows
from .create_cv_folds import FOLD_COUNT, read_fold_assignments
from .preprocessing import (
    CLASS_TO_INDEX,
    ChestXRayDataset,
    get_evaluation_transforms,
    get_train_transforms,
    get_vit_evaluation_transforms,
    get_vit_train_transforms,
)


def create_fold_loaders(
    project_root: str | Path,
    fold_file: str | Path,
    validation_fold: int,
    batch_size: int,
    shuffle_seed: int = 42,
    *,
    model: str = "densenet",
) -> tuple[DataLoader, DataLoader]:
    """Create training and validation loaders for one saved fold and model."""
    if type(validation_fold) is not int or validation_fold not in range(1, FOLD_COUNT + 1):
        raise ValueError(f"Validation fold must be an integer from 1 to {FOLD_COUNT}")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Batch size must be a positive integer")
    if model not in {"densenet", "vit"}:
        raise ValueError("Preprocessing model must be 'densenet' or 'vit'")

    root = Path(project_root).resolve()
    folds_path = root / fold_file
    rows = list(read_manifest_rows(root))
    training = [row for row in rows if row[0] in {"train", "val"}]
    labels = {image_path: label for _, label, image_path, _ in training}
    assignments = read_fold_assignments(folds_path, labels)

    with folds_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or "group_id" not in reader.fieldnames:
            raise ValueError("Fold file must contain a group_id column")
        for row in reader:
            path = row["image_path"].strip()
            group = row["group_id"]
            if not group or not group.strip():
                raise ValueError(f"Missing group_id for fold image: {path}")
            group = group.strip()
            if group not in assignments or assignments[group] != assignments[path]:
                raise ValueError(f"Fold group is missing or crosses folds: {group}")

    data = pd.DataFrame(
        [
            {
                "image_path": image_path,
                "label": label,
                "split": "val" if assignments[image_path] == str(validation_fold) else "train",
            }
            for _, label, image_path, _ in training
        ]
    )
    for split in ("train", "val"):
        if set(data.loc[data["split"] == split, "label"]) != set(CLASS_TO_INDEX):
            raise ValueError(f"Fold {validation_fold} {split} portion must contain both classes")

    if model == "vit":
        train_transform = get_vit_train_transforms()
        validation_transform = get_vit_evaluation_transforms()
    else:
        train_transform = get_train_transforms()
        validation_transform = get_evaluation_transforms()
    train_dataset = ChestXRayDataset(data, root, "train", train_transform)
    validation_dataset = ChestXRayDataset(data, root, "val", validation_transform)
    generator = torch.Generator().manual_seed(shuffle_seed)
    return (
        DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator),
        DataLoader(validation_dataset, batch_size=batch_size, shuffle=False),
    )
