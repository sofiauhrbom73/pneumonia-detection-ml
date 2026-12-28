import csv
import hashlib
import io
import sys
from collections import Counter
from pathlib import Path

import sklearn
from sklearn.model_selection import StratifiedGroupKFold

try:
    from .audit_splits import PNEUMONIA_KEY, read_manifest_rows
except ImportError:
    from audit_splits import PNEUMONIA_KEY, read_manifest_rows


FOLD_COUNT = 3
RANDOM_SEED = 42


def read_fold_assignments(folds_path: str | Path, training_labels: dict[str, str]):
    assignments = {}
    with Path(folds_path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if (
            reader.fieldnames is None
            or len(reader.fieldnames) != len(set(reader.fieldnames))
            or not {"image_path", "label", "fold"}.issubset(reader.fieldnames)
        ):
            raise ValueError("Fold file must contain image_path, label, and fold columns")
        for line, row in enumerate(reader, start=2):
            if None in row or any(
                not row[key] or not row[key].strip()
                for key in ("image_path", "label", "fold")
            ):
                raise ValueError(f"Missing or extra fields in fold file row {line}")
            path = row["image_path"].strip()
            label = row["label"].strip().upper()
            fold = row["fold"].strip()
            if path in assignments:
                raise ValueError(f"Duplicate image in fold file: {path}")
            if path not in training_labels:
                raise ValueError(f"Fold file contains an image outside train/validation: {path}")
            if label != training_labels[path]:
                raise ValueError(f"Fold file label does not match manifest: {path}")
            if fold not in {str(number) for number in range(1, FOLD_COUNT + 1)}:
                raise ValueError(f"Invalid fold number in row {line}: {fold}")
            assignments[path] = fold

    missing = training_labels.keys() - assignments.keys()
    if missing:
        raise ValueError(f"Fold file is missing {len(missing)} train/validation images")
    if set(assignments.values()) != {str(number) for number in range(1, FOLD_COUNT + 1)}:
        raise ValueError("Fold file does not contain every expected fold")
    return assignments


def create_folds(project_root: str | Path):
    rows = sorted(read_manifest_rows(project_root), key=lambda row: row[2])
    parents = list(range(len(rows)))
    hashes = {}
    filename_keys = {}

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def join(left, right):
        left, right = find(left), find(right)
        if left != right:
            parents[max(left, right)] = min(left, right)

    for index, (_, label, image_path, path) in enumerate(rows):
        digest = hashlib.sha256()
        with path.open("rb") as image:
            for block in iter(lambda: image.read(1024 * 1024), b""):
                digest.update(block)
        content_hash = digest.digest()
        if content_hash in hashes:
            other_index = hashes[content_hash]
            if rows[other_index][1] != label:
                raise ValueError(f"Identical files have conflicting labels: {image_path}")
            join(index, other_index)
        else:
            hashes[content_hash] = index

        if label == "PNEUMONIA":
            match = PNEUMONIA_KEY.match(path.name)
            if not match:
                raise ValueError(f"Unrecognized PNEUMONIA filename: {image_path}")
            key = (match.group(1).lower(), match.group(2).lower())
            if key in filename_keys:
                join(index, filename_keys[key])
            else:
                filename_keys[key] = index

    groups = [find(index) for index in range(len(rows))]
    test_groups = {groups[index] for index, row in enumerate(rows) if row[0] == "test"}
    training = [index for index, row in enumerate(rows) if row[0] in {"train", "val"}]
    if not test_groups:
        raise ValueError("The manifest has no test images")
    if any(groups[index] in test_groups for index in training):
        raise ValueError("A content or filename group crosses the test boundary")

    labels = [rows[index][1] for index in training]
    training_groups = [groups[index] for index in training]
    for label in ("NORMAL", "PNEUMONIA"):
        label_groups = {group for group, value in zip(training_groups, labels) if value == label}
        if len(label_groups) < FOLD_COUNT:
            raise ValueError(f"{label} needs at least {FOLD_COUNT} distinct groups")

    assignments = {}
    splitter = StratifiedGroupKFold(
        n_splits=FOLD_COUNT, shuffle=True, random_state=RANDOM_SEED
    )
    for fold, (_, validation) in enumerate(
        splitter.split(training, labels, training_groups), start=1
    ):
        if {labels[index] for index in validation} != {"NORMAL", "PNEUMONIA"}:
            raise ValueError(f"Fold {fold} does not contain both classes")
        for index in validation:
            assignments[training[index]] = fold

    return [
        {
            "image_path": rows[index][2],
            "label": rows[index][1],
            "fold": assignments[index],
            "group_id": rows[groups[index]][2],
        }
        for index in training
    ]


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "data" / "cv_folds.csv"
    try:
        folds = create_folds(root)
        contents = io.StringIO(newline="")
        writer = csv.DictWriter(contents, fieldnames=["image_path", "label", "fold", "group_id"])
        writer.writeheader()
        writer.writerows(folds)
        with output.open("x", encoding="utf-8", newline="") as file:
            file.write(contents.getvalue())
    except (OSError, ValueError, csv.Error) as error:
        print(f"Fold creation error: {error}", file=sys.stderr)
        return 1

    counts = Counter((row["fold"], row["label"]) for row in folds)
    print(f"Saved {len(folds)} training images to {output}")
    print(f"Folds: {FOLD_COUNT}; seed: {RANDOM_SEED}; scikit-learn: {sklearn.__version__}")
    for fold in range(1, FOLD_COUNT + 1):
        print(f"  Fold {fold}: NORMAL {counts[fold, 'NORMAL']}, PNEUMONIA {counts[fold, 'PNEUMONIA']}")
    print("Test images are excluded. Folds remain provisional until leakage risks are reviewed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
