"""Compare saved cross-validation reports without evaluating the test set."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from .fold_data import create_fold_loaders
from .models import load_checkpoint
from .preprocessing import CLASS_TO_INDEX
from .train_cv import METRIC_NAMES, file_sha256
from .vit_model import load_vit_checkpoint


MODEL_NAMES = ("DenseNet121", "ViT")
METRIC_LABELS = {
    "balanced_accuracy": "Balanced accuracy",
    "accuracy": "Accuracy",
    "pneumonia_precision": "Pneumonia precision",
    "pneumonia_recall": "Pneumonia recall",
    "normal_recall": "Normal recall",
    "pneumonia_f1": "Pneumonia F1",
    "roc_auc": "ROC-AUC",
}


def read_reports(densenet_dir, vit_dir):
    reports = {}
    for model, directory in zip(MODEL_NAMES, (densenet_dir, vit_dir)):
        with (Path(directory) / "results.json").open(encoding="utf-8") as file:
            report = json.load(file)
        if report["model"] != model:
            raise ValueError(f"Expected {model} report in {directory}")
        if [fold["fold"] for fold in report["folds"]] != [1, 2, 3]:
            raise ValueError(f"{model} report must contain folds 1, 2, and 3 in order")
        for fold in report["folds"]:
            if not fold["history"] or fold["selected_epoch"] != fold["history"][-1]["epoch"]:
                raise ValueError(f"{model} fold {fold['fold']} is not a final-epoch report")
            for name in METRIC_NAMES:
                value = fold["metrics"][name]
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f"Invalid {name} in {model} fold {fold['fold']}")
        reports[model] = report
    for key in ("fold_file_sha256", "manifest_sha256"):
        if reports["DenseNet121"][key] != reports["ViT"][key]:
            raise ValueError(f"Reports have different {key} values")
    return reports


def _save_figure(figure, path):
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def write_mermaid_reports(reports, output):
    def chart(title, x_title, categories, y_title, y_max, series):
        labels = ", ".join(json.dumps(str(value)) for value in categories)
        lines = [
            "```mermaid",
            "xychart-beta",
            f'    title "{title}"',
            f'    x-axis "{x_title}" [{labels}]',
            f'    y-axis "{y_title}" 0 --> {y_max:.6f}',
        ]
        for kind, values in series:
            if len(values) != len(categories) or any(
                not math.isfinite(value) or value < 0 or value > y_max for value in values
            ):
                raise ValueError(f"Invalid chart values for {title}")
            lines.append(f"    {kind} [{', '.join(f'{value:.6f}' for value in values)}]")
        return "\n".join([*lines, "```", ""])

    text = [
        "# Validation comparison: Mermaid charts",
        "",
        "These charts show the initial cross-validation runs, not test results. "
        "Patient and image overlap risks remain unresolved.",
        "Values are rounded to six decimal places; see [the CSV](validation_metrics.csv) "
        "for per-fold values and summary statistics.",
        "",
        "## Mean validation metrics",
        "",
        "BA = balanced accuracy, Acc = accuracy, Prec = pneumonia precision, "
        "P Rec = pneumonia recall, N Rec = normal recall.",
        "",
    ]
    for model in MODEL_NAMES:
        means = [float(np.mean([fold["metrics"][name] for fold in reports[model]["folds"]]))
                 for name in METRIC_NAMES]
        text.append(chart(
            f"{model}: mean validation metrics", "Metric",
            ["BA", "Acc", "Prec", "P Rec", "N Rec", "F1", "ROC-AUC"],
            "Score", 1, [("bar", means)],
        ))
    text.extend(["## Final-epoch balanced accuracy by fold", ""])
    for model in MODEL_NAMES:
        text.append(chart(
            f"{model}: validation folds", "Fold", [1, 2, 3], "Balanced accuracy", 1,
            [("bar", [fold["metrics"]["balanced_accuracy"] for fold in reports[model]["folds"]])],
        ))
    text.extend([
        "## Loss by epoch",
        "",
        "Bars show training loss; the line shows validation loss. Vertical scales differ between charts.",
        "",
    ])
    for model in MODEL_NAMES:
        for fold in reports[model]["folds"]:
            history = fold["history"]
            training = [entry["training_loss"] for entry in history]
            validation = [entry["validation_loss"] for entry in history]
            maximum = max(0.01, math.ceil(max(*training, *validation) * 100) / 100)
            text.append(chart(
                f"{model}: fold {fold['fold']} loss", "Epoch",
                [entry["epoch"] for entry in history], "Loss", maximum,
                [("bar", training), ("line", validation)],
            ))
    text.extend(["## Validation balanced accuracy by epoch", ""])
    for model in MODEL_NAMES:
        for fold in reports[model]["folds"]:
            history = fold["history"]
            text.append(chart(
                f"{model}: fold {fold['fold']} balanced accuracy", "Epoch",
                [entry["epoch"] for entry in history], "Balanced accuracy", 1,
                [("line", [entry["metrics"]["balanced_accuracy"] for entry in history])],
            ))
    with (Path(output) / "validation_mermaid.md").open("x", encoding="utf-8", newline="\n") as file:
        file.write("\n".join(text))


def plot_reports(reports, output):
    output = Path(output)
    rows = []
    for model, report in reports.items():
        for name in METRIC_NAMES:
            values = [fold["metrics"][name] for fold in report["folds"]]
            rows.append([model, name, *values, float(np.mean(values)), float(np.std(values))])
    with (output / "validation_metrics.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "metric", "fold_1", "fold_2", "fold_3", "mean", "population_std"])
        writer.writerows(rows)

    figure, axis = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(METRIC_NAMES))
    for index, model in enumerate(MODEL_NAMES):
        means = [np.mean([fold["metrics"][name] for fold in reports[model]["folds"]]) for name in METRIC_NAMES]
        bars = axis.barh(positions + (index - 0.5) * 0.36, means, height=0.36, label=model)
        for bar, value in zip(bars, means):
            axis.text(max(value - 0.01, 0), bar.get_y() + bar.get_height() / 2,
                      f"{value:.4f}", ha="right", va="center", color="white", fontsize=8)
    axis.set_yticks(positions, [METRIC_LABELS[name] for name in METRIC_NAMES])
    axis.set(xlim=(0, 1), xlabel="Mean validation score", title="Cross-validation metrics (three folds)")
    axis.invert_yaxis()
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    _save_figure(figure, output / "validation_metrics.png")

    figure, axis = plt.subplots(figsize=(7, 4))
    for model in MODEL_NAMES:
        axis.plot([1, 2, 3], [fold["metrics"]["balanced_accuracy"] for fold in reports[model]["folds"]], marker="o", label=model)
    axis.set(xticks=[1, 2, 3], ylim=(0, 1), xlabel="Validation fold", ylabel="Balanced accuracy", title="Final-epoch validation by fold")
    axis.legend()
    _save_figure(figure, output / "validation_folds.png")

    figure, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for row, model in enumerate(MODEL_NAMES):
        for column, fold in enumerate(reports[model]["folds"]):
            history = fold["history"]
            epochs = [entry["epoch"] for entry in history]
            axis = axes[row, column]
            axis.plot(epochs, [entry["training_loss"] for entry in history], label="Training loss")
            axis.plot(epochs, [entry["validation_loss"] for entry in history], label="Validation loss")
            axis.set(title=f"{model}, fold {fold['fold']}", xlabel="Epoch", ylabel="Loss")
            axis.legend(fontsize="small")
    figure.suptitle("Training and validation loss")
    _save_figure(figure, output / "validation_loss.png")

    figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for axis, model in zip(axes, MODEL_NAMES):
        for fold in reports[model]["folds"]:
            history = fold["history"]
            axis.plot([entry["epoch"] for entry in history],
                      [entry["metrics"]["balanced_accuracy"] for entry in history],
                      marker="o", label=f"Fold {fold['fold']}")
        axis.set(title=model, xlabel="Epoch", ylabel="Validation balanced accuracy", ylim=(0, 1))
        axis.legend()
    figure.suptitle("Validation balanced accuracy by epoch")
    _save_figure(figure, output / "validation_history.png")
    write_mermaid_reports(reports, output)


def validation_predictions(root, fold_file, model, directory, report, device, batch_size):
    from .metrics import calculate_metrics
    from sklearn.metrics import balanced_accuracy_score, recall_score

    all_labels, all_predictions, all_probabilities = [], [], []
    fold_matrices = []
    loader_model = "vit" if model == "ViT" else "densenet"
    for fold in report["folds"]:
        number = fold["fold"]
        _, validation = create_fold_loaders(root, fold_file, number, batch_size, model=loader_model)
        if len(validation.dataset) != fold["validation_count"]:
            raise ValueError(f"{model} fold {number} validation count differs from report")
        path = Path(directory) / f"fold_{number}.pth"
        loader = load_vit_checkpoint if model == "ViT" else load_checkpoint
        network, checkpoint = loader(path, device)
        if checkpoint["epoch"] != fold["selected_epoch"]:
            raise ValueError(f"{model} fold {number} checkpoint epoch differs from report")
        if checkpoint["class_to_index"] != CLASS_TO_INDEX:
            raise ValueError(f"{model} fold {number} checkpoint class mapping differs")
        network.eval()
        labels, predictions, probabilities = [], [], []
        with torch.inference_mode():
            for images, batch_labels in validation:
                logits = network(images.to(device))
                if logits.shape != (len(batch_labels), 2) or not torch.isfinite(logits).all():
                    raise ValueError(f"Invalid logits in {model} fold {number}")
                labels.extend(batch_labels.tolist())
                predictions.extend(logits.argmax(dim=1).cpu().tolist())
                probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
        metrics = calculate_metrics(labels, predictions, probabilities)
        actual = {
            "balanced_accuracy": balanced_accuracy_score(labels, predictions),
            "accuracy": metrics["accuracy"],
            "pneumonia_precision": metrics["precision"],
            "pneumonia_recall": metrics["recall"],
            "normal_recall": recall_score(labels, predictions, pos_label=0, zero_division=0),
            "pneumonia_f1": metrics["f1_score"],
            "roc_auc": metrics["roc_auc"],
        }
        for name, value in actual.items():
            if not math.isclose(value, fold["metrics"][name], abs_tol=0.0001, rel_tol=0):
                raise ValueError(f"{model} fold {number} {name} differs from its saved report: {value:.6f} versus {fold['metrics'][name]:.6f}")
        fold_matrices.append(confusion_matrix(labels, predictions, labels=[0, 1]))
        all_labels.extend(labels)
        all_predictions.extend(predictions)
        all_probabilities.extend(probabilities)
        print(f"{model} fold {number}: verified {len(labels)} validation predictions", flush=True)
        del network, checkpoint
    return all_labels, all_predictions, all_probabilities, fold_matrices


def plot_predictions(predictions, output):
    figure, axes = plt.subplots(2, 4, figsize=(14, 7))
    for row, model in enumerate(MODEL_NAMES):
        labels, predicted, _, matrices = predictions[model]
        matrices = [*matrices, confusion_matrix(labels, predicted, labels=[0, 1])]
        for column, matrix in enumerate(matrices):
            axis = axes[row, column]
            axis.imshow(matrix, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    axis.text(j, i, str(matrix[i, j]), ha="center", va="center",
                              color="white" if matrix[i, j] > matrix.max() / 2 else "black")
            axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Normal", "Pneumonia"],
                     yticklabels=["Normal", "Pneumonia"], xlabel="Predicted", ylabel="Actual",
                     title=f"{model}: " + (f"fold {column + 1}" if column < 3 else "pooled"))
    figure.suptitle("Validation confusion matrices")
    _save_figure(figure, output / "validation_confusion_matrices.png")

    figure, axis = plt.subplots(figsize=(7, 6))
    for model in MODEL_NAMES:
        labels, _, probabilities, _ = predictions[model]
        false_positive, true_positive, _ = roc_curve(labels, probabilities)
        axis.plot(false_positive, true_positive,
                  label=f"{model} (pooled AUC {roc_auc_score(labels, probabilities):.4f})")
    axis.plot([0, 1], [0, 1], "--", color="gray", label="Chance")
    axis.set(xlabel="False positive rate", ylabel="True positive rate",
             title="Pooled out-of-fold validation ROC curves", xlim=(0, 1), ylim=(0, 1))
    axis.legend()
    _save_figure(figure, output / "validation_roc.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--densenet-dir", type=Path, required=True)
    parser.add_argument("--vit-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-inference", action="store_true")
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--fold-file", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.validation_inference and (args.project_root is None or args.fold_file is None):
        parser.error("--validation-inference requires --project-root and --fold-file")
    if args.validation_inference and args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    reports = read_reports(args.densenet_dir, args.vit_dir)
    if args.validation_inference:
        fold_file = args.fold_file if args.fold_file.is_absolute() else args.project_root / args.fold_file
        for report in reports.values():
            if file_sha256(fold_file) != report["fold_file_sha256"]:
                raise ValueError("Fold file checksum differs from the saved reports")
            if file_sha256(args.project_root / "data" / "splits.csv") != report["manifest_sha256"]:
                raise ValueError("Manifest checksum differs from the saved reports")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    plot_reports(reports, args.output_dir)
    if args.validation_inference:
        predictions = {}
        for model, directory in zip(MODEL_NAMES, (args.densenet_dir, args.vit_dir)):
            predictions[model] = validation_predictions(
                args.project_root, fold_file, model, directory,
                reports[model], torch.device(args.device), args.batch_size,
            )
        plot_predictions(predictions, args.output_dir)
    print(f"Saved validation comparison to {args.output_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"Validation comparison error: {error}", file=sys.stderr)
        raise SystemExit(1)
