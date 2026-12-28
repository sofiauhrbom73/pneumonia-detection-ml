import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .audit_splits import read_manifest_rows
from .create_cv_folds import FOLD_COUNT, read_fold_assignments


def evaluate_baseline(
    project_root: str | Path, fold_file: str | Path = Path("data") / "cv_folds.csv"
):
    root = Path(project_root)
    rows = list(read_manifest_rows(root))
    if not any(split == "test" for split, _, _, _ in rows):
        raise ValueError("Manifest has no test images")

    training = {
        path: label for split, label, path, _ in rows if split in {"train", "val"}
    }
    assignments = read_fold_assignments(root / fold_file, training)
    results = []

    for fold in range(1, FOLD_COUNT + 1):
        train_labels = [
            label for path, label in training.items() if assignments[path] != str(fold)
        ]
        validation_labels = [
            label for path, label in training.items() if assignments[path] == str(fold)
        ]
        if set(train_labels) != {"NORMAL", "PNEUMONIA"} or set(validation_labels) != {
            "NORMAL", "PNEUMONIA"
        }:
            raise ValueError(f"Fold {fold} requires both classes in training and validation")

        model = DummyClassifier(strategy="most_frequent")
        model.fit(np.zeros((len(train_labels), 1)), train_labels)
        features = np.zeros((len(validation_labels), 1))
        predictions = model.predict(features)
        pneumonia_index = list(model.classes_).index("PNEUMONIA")
        probabilities = model.predict_proba(features)[:, pneumonia_index]

        results.append(
            {
                "fold": fold,
                "training_count": len(train_labels),
                "validation_count": len(validation_labels),
                "predicted_class": predictions[0],
                "balanced_accuracy": balanced_accuracy_score(validation_labels, predictions),
                "accuracy": accuracy_score(validation_labels, predictions),
                "pneumonia_precision": precision_score(
                    validation_labels, predictions, pos_label="PNEUMONIA", zero_division=0
                ),
                "pneumonia_recall": recall_score(
                    validation_labels, predictions, pos_label="PNEUMONIA", zero_division=0
                ),
                "normal_recall": recall_score(
                    validation_labels, predictions, pos_label="NORMAL", zero_division=0
                ),
                "pneumonia_f1": f1_score(
                    validation_labels, predictions, pos_label="PNEUMONIA", zero_division=0
                ),
                "roc_auc": roc_auc_score(
                    [label == "PNEUMONIA" for label in validation_labels], probabilities
                ),
            }
        )
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate the majority-class baseline on CV folds.")
    parser.add_argument("--fold-file", default=str(Path("data") / "cv_folds.csv"))
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        results = evaluate_baseline(root, arguments.fold_file)
    except (OSError, ValueError, csv.Error) as error:
        print(f"Baseline error: {error}", file=sys.stderr)
        return 1

    metrics = (
        "balanced_accuracy",
        "accuracy",
        "pneumonia_precision",
        "pneumonia_recall",
        "normal_recall",
        "pneumonia_f1",
        "roc_auc",
    )
    print("Provisional cross-validation baseline; test images are not evaluated.")
    fold_path = root / arguments.fold_file
    print(f"Fold file: {fold_path}")
    if fold_path.resolve() == (root / "data" / "cv_folds.csv").resolve():
        print("Warning: the original filename-based folds have known mapped-identifier overlaps.")
    for result in results:
        print(
            f"\nFold {result['fold']}: train {result['training_count']}, "
            f"validation {result['validation_count']}, predicts {result['predicted_class']}"
        )
        for metric in metrics:
            print(f"  {metric}: {result[metric]:.4f}")
    print("\nAcross-fold mean and population standard deviation:")
    for metric in metrics:
        values = [result[metric] for result in results]
        print(f"  {metric}: {np.mean(values):.4f} +/- {np.std(values):.4f}")
    print("\nNear-duplicate and patient-overlap risks remain unresolved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
