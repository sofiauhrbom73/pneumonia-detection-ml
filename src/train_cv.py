import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from collections.abc import Callable
from functools import partial
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import numpy as np
import sklearn
import torch
import torchvision
from sklearn.metrics import balanced_accuracy_score, recall_score
from torch import nn

from .create_cv_folds import FOLD_COUNT
from .fold_data import create_fold_loaders
from .metrics import calculate_metrics
from .models import create_densenet121, save_checkpoint
from .train import set_seed, train_epoch
from .vit_model import (
    VIT_CHECKPOINT,
    VIT_REVISION,
    ViTClassifier,
    create_vit_classifier,
    save_vit_checkpoint,
)


METRIC_NAMES = (
    "balanced_accuracy",
    "accuracy",
    "pneumonia_precision",
    "pneumonia_recall",
    "normal_recall",
    "pneumonia_f1",
    "roc_auc",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate_fold(model, loader, criterion, device, progress: Callable[[], None] | None = None):
    model.eval()
    labels = []
    predictions = []
    probabilities = []
    total_loss = 0.0
    with torch.no_grad():
        for images, batch_labels in loader:
            images = images.to(device)
            batch_labels = batch_labels.to(device)
            logits = model(images)
            loss = criterion(logits, batch_labels)
            total_loss += loss.item() * images.size(0)
            labels.extend(batch_labels.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
            if progress is not None:
                progress()

    validation_loss = total_loss / len(loader.dataset)
    if not math.isfinite(validation_loss) or not all(math.isfinite(p) for p in probabilities):
        raise ValueError("Validation produced non-finite loss or probabilities")
    metrics = calculate_metrics(labels, predictions, probabilities)
    return validation_loss, {
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "accuracy": float(metrics["accuracy"]),
        "pneumonia_precision": float(metrics["precision"]),
        "pneumonia_recall": float(metrics["recall"]),
        "normal_recall": float(recall_score(labels, predictions, pos_label=0, zero_division=0)),
        "pneumonia_f1": float(metrics["f1_score"]),
        "roc_auc": float(metrics["roc_auc"]),
    }


def _format_duration(seconds: float) -> str:
    whole_seconds = max(0, int(seconds))
    hours, remainder = divmod(whole_seconds, 3600)
    minutes, remaining_seconds = divmod(remainder, 60)
    return f"{hours:02}:{minutes:02}:{remaining_seconds:02}"


class _CVProgress:
    def __init__(self, total_batches: int):
        self.total_batches = total_batches
        self.completed_batches = 0
        self.started = monotonic()
        self.last_report = self.started
        print(f"Cross-validation: 0/{total_batches} batches; preparing first model.", flush=True)

    def update(self, phase: str) -> None:
        self.completed_batches += 1
        now = monotonic()
        if (
            self.completed_batches == 1
            or self.completed_batches == self.total_batches
            or now - self.last_report >= 30
        ):
            elapsed = now - self.started
            remaining = (
                "estimating"
                if self.completed_batches == 1 and self.total_batches > 1
                else _format_duration(
                    elapsed / self.completed_batches * (self.total_batches - self.completed_batches)
                )
            )
            print(
                f"{phase}: {self.completed_batches}/{self.total_batches} batches; "
                f"elapsed {_format_duration(elapsed)}; estimated remaining batches {remaining}",
                flush=True,
            )
            self.last_report = now


def run_cross_validation(
    project_root: str | Path,
    fold_file: str | Path,
    output_dir: str | Path,
    epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 0.0001,
    seed: int = 42,
    weights: str = "imagenet",
    model: str = "densenet",
    show_progress: bool = False,
):
    if type(epochs) is not int or epochs < 1:
        raise ValueError("Epoch count must be a positive integer")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Batch size must be a positive integer")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an integer from 0 to 2**32 - 1")
    if weights not in {"imagenet", "random"}:
        raise ValueError("Weights must be 'imagenet' or 'random'")
    if model not in {"densenet", "vit"}:
        raise ValueError("Model must be 'densenet' or 'vit'")

    root = Path(project_root).resolve()
    fold_path = (root / fold_file).resolve()
    manifest_path = root / "data" / "splits.csv"
    if fold_path == (root / "data" / "cv_folds.csv").resolve():
        raise ValueError("The original filename-based folds have known identifier overlaps")
    fold_hash = file_sha256(fold_path)
    manifest_hash = file_sha256(manifest_path)
    loaders = [
        create_fold_loaders(
            root, fold_path, fold, batch_size, shuffle_seed=seed,
            **({"model": "vit"} if model == "vit" else {}),
        )
        for fold in range(1, FOLD_COUNT + 1)
    ]
    if file_sha256(fold_path) != fold_hash or file_sha256(manifest_path) != manifest_hash:
        raise ValueError("Manifest or fold file changed while preparing loaders")

    output = root / output_dir
    output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    progress = (
        _CVProgress(epochs * sum(len(train) + len(validation) for train, validation in loaders))
        if show_progress else None
    )
    results = []
    for fold, (train_loader, validation_loader) in enumerate(loaders, start=1):
        if file_sha256(fold_path) != fold_hash or file_sha256(manifest_path) != manifest_hash:
            raise ValueError("Manifest or fold file changed during cross-validation")
        set_seed(seed)
        fold_model = (
            create_vit_classifier(pretrained=weights == "imagenet")
            if model == "vit" else create_densenet121(pretrained=weights == "imagenet")
        ).to(device)
        optimizer = torch.optim.Adam(fold_model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        checkpoint_path = output / f"fold_{fold}.pth"
        history = []

        for epoch in range(1, epochs + 1):
            label = f"Fold {fold}/{FOLD_COUNT}, epoch {epoch}/{epochs}"
            training_progress = partial(progress.update, f"{label}, training") if progress else None
            validation_progress = partial(progress.update, f"{label}, validation") if progress else None
            training_loss = train_epoch(
                fold_model, train_loader, criterion, optimizer, device, training_progress
            )
            if not math.isfinite(training_loss):
                raise ValueError(f"Fold {fold} produced non-finite training loss")
            validation_loss, metrics = evaluate_fold(
                fold_model, validation_loader, criterion, device, validation_progress
            )
            score = metrics["balanced_accuracy"]
            print(
                f"Fold {fold}, epoch {epoch}/{epochs}: train loss {training_loss:.4f}, "
                f"validation loss {validation_loss:.4f}, balanced accuracy {score:.4f}"
            )
            history.append(
                {
                    "epoch": epoch,
                    "training_loss": training_loss,
                    "validation_loss": validation_loss,
                    "metrics": metrics,
                }
            )
        if model == "vit":
            if not isinstance(fold_model, ViTClassifier):
                raise TypeError("ViT model factory returned an incompatible model")
            save_vit_checkpoint(fold_model, checkpoint_path, epoch, validation_loss)
        else:
            save_checkpoint(fold_model, checkpoint_path, epoch, validation_loss)
        results.append(
            {
                "fold": fold,
                "training_count": len(train_loader.dataset),
                "validation_count": len(validation_loader.dataset),
                "selected_epoch": epoch,
                "validation_loss": validation_loss,
                "checkpoint": checkpoint_path.name,
                "metrics": metrics,
                "history": history,
            }
        )

    if file_sha256(fold_path) != fold_hash or file_sha256(manifest_path) != manifest_hash:
        raise ValueError("Manifest or fold file changed during cross-validation")
    summary = {
        name: {
            "mean": float(np.mean([result["metrics"][name] for result in results])),
            "population_std": float(np.std([result["metrics"][name] for result in results])),
        }
        for name in METRIC_NAMES
    }
    report = {
        "model": "ViT" if model == "vit" else "DenseNet121",
        "pretrained_weights": (
            (VIT_CHECKPOINT if model == "vit" else "DenseNet121_Weights.IMAGENET1K_V1")
            if weights == "imagenet" else None
        ),
        "fold_file": str(fold_path),
        "fold_file_sha256": fold_hash,
        "manifest_sha256": manifest_hash,
        "epochs": epochs,
        "batch_size": batch_size,
        "optimizer": "Adam",
        "trainable_parameters": "all",
        "learning_rate": learning_rate,
        "seed": seed,
        "checkpoint_selection": "final epoch",
        "device": str(device),
        "preprocessing": {
            "training": repr(loaders[0][0].dataset.transform),
            "validation": repr(loaders[0][1].dataset.transform),
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "folds": results,
        "summary": summary,
    }
    if model == "vit":
        report["pretrained_revision"] = VIT_REVISION if weights == "imagenet" else None
        report["versions"]["transformers"] = version("transformers")
    with (output / "results.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    for name in METRIC_NAMES:
        print(f"{name}: {summary[name]['mean']:.4f} +/- {summary[name]['population_std']:.4f}")
    print(f"Saved fold checkpoints and results to {output}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Train a model on three saved CV folds.")
    parser.add_argument("--fold-file", required=True, help="Path to the saved mapped fold CSV.")
    parser.add_argument("--output-dir", required=True, help="New directory for checkpoints and results.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", choices=("densenet", "vit"), default="densenet")
    parser.add_argument("--progress", action="store_true", help="Print batch progress and an approximate ETA.")
    parser.add_argument(
        "--weights", choices=("imagenet", "random"), default="imagenet",
        help="Starting weights for each fold (default: imagenet).",
    )
    arguments = parser.parse_args()
    try:
        name = "ViT" if arguments.model == "vit" else "DenseNet121"
        print(f"{name} starting weights: {arguments.weights}. The test set is not evaluated.")
        run_cross_validation(
            Path(__file__).resolve().parents[1],
            arguments.fold_file,
            arguments.output_dir,
            arguments.epochs,
            arguments.batch_size,
            arguments.learning_rate,
            arguments.seed,
            arguments.weights,
            arguments.model,
            arguments.progress,
        )
    except (OSError, ValueError, RuntimeError, csv.Error) as error:
        print(f"Cross-validation error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
