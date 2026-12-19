import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from torchvision import models
from torch import nn

try:
    from .data_loader import load_split_manifest
    from .preprocessing import (
        ChestXRayDataset,
        get_evaluation_transforms,
    )
except ImportError:
    from data_loader import load_split_manifest
    from preprocessing import (
        ChestXRayDataset,
        get_evaluation_transforms,
    )


def load_model(model_path: str | Path, device):
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Saved model not found: {model_path}")

    checkpoint = torch.load(model_path, map_location=device)
    model = models.densenet121(weights=None)
    model.classifier = nn.Linear(model.classifier.in_features, 2)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def calculate_metrics(labels, predictions, probabilities):
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1_score": f1_score(labels, predictions, zero_division=0),
        "roc_auc": roc_auc_score(labels, probabilities),
    }


def save_confusion_matrix(labels, predictions, output_path):
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(6, 5))

    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["NORMAL", "PNEUMONIA"],
        yticklabels=["NORMAL", "PNEUMONIA"],
        xlabel="Predicted label",
        ylabel="True label",
        title="Test Set Confusion Matrix",
    )

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > matrix.max() / 2 else "black",
            )

    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)

    return matrix


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Evaluate a trained DenseNet121 pneumonia classifier."
    )
    parser.add_argument(
        "--model",
        default="models/densenet121.pth",
        help="Path to the saved model.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--output",
        default="figures/confusion_matrix.png",
    )
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    project_root = Path(__file__).resolve().parents[1]

    if arguments.batch_size < 1:
        raise ValueError("Batch size must be at least 1")

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_model(project_root / arguments.model, device)

        data = load_split_manifest(project_root)
        test_dataset = ChestXRayDataset(
            data,
            project_root,
            "test",
            get_evaluation_transforms(),
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=arguments.batch_size,
            shuffle=False,
            num_workers=0,
        )

        labels = []
        predictions = []
        pneumonia_probabilities = []

        with torch.no_grad():
            for images, batch_labels in test_loader:
                images = images.to(device)
                logits = model(images)
                probabilities = torch.softmax(logits, dim=1)
                batch_predictions = torch.argmax(probabilities, dim=1)

                labels.extend(batch_labels.tolist())
                predictions.extend(batch_predictions.cpu().tolist())
                pneumonia_probabilities.extend(
                    probabilities[:, 1].cpu().tolist()
                )

        metrics = calculate_metrics(
            labels,
            predictions,
            pneumonia_probabilities,
        )
        matrix = save_confusion_matrix(
            labels,
            predictions,
            project_root / arguments.output,
        )

        print("Test metrics:")
        for metric_name, value in metrics.items():
            print(f"{metric_name}: {value:.4f}")

        print("\nConfusion matrix:")
        print(matrix)
        print(
            "\nClassification report:\n",
            classification_report(
                labels,
                predictions,
                target_names=["NORMAL", "PNEUMONIA"],
                zero_division=0,
            ),
        )
        print(f"Saved confusion matrix to {project_root / arguments.output}")
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as error:
        print(f"Evaluation error: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())