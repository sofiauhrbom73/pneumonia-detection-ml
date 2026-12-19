import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

try:
    from .data_loader import load_split_manifest
    from .preprocessing import (
        ChestXRayDataset,
        get_evaluation_transforms,
        get_train_transforms,
    )
except ImportError:
    from data_loader import load_split_manifest
    from preprocessing import (
        ChestXRayDataset,
        get_evaluation_transforms,
        get_train_transforms,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_model() -> nn.Module:
    model = models.densenet121(weights=None)
    model.classifier = nn.Linear(model.classifier.in_features, 2)
    return model


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


def evaluate_loss(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train a DenseNet121 pneumonia classifier.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="models/densenet121.pth")
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    project_root = Path(__file__).resolve().parents[1]
    set_seed(arguments.seed)

    if arguments.epochs < 1:
        raise ValueError("Epoch count must be at least 1")
    if arguments.batch_size < 1:
        raise ValueError("Batch size must be at least 1")
    if arguments.learning_rate <= 0:
        raise ValueError("Learning rate must be positive")

    try:
        data = load_split_manifest(project_root)
        train_dataset = ChestXRayDataset(
            data,
            project_root,
            "train",
            get_train_transforms(),
        )
        val_dataset = ChestXRayDataset(
            data,
            project_root,
            "val",
            get_evaluation_transforms(),
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = create_model().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=arguments.learning_rate,
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=arguments.batch_size,
            shuffle=True,
            num_workers=0,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=arguments.batch_size,
            shuffle=False,
            num_workers=0,
        )

        best_validation_loss = float("inf")
        output_path = project_root / arguments.output
        output_path.parent.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, arguments.epochs + 1):
            train_loss = train_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
            )
            validation_loss = evaluate_loss(
                model,
                val_loader,
                criterion,
                device,
            )

            print(
                f"Epoch {epoch}/{arguments.epochs} "
                f"- train loss: {train_loss:.4f} "
                f"- validation loss: {validation_loss:.4f}"
            )

            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "validation_loss": validation_loss,
                        "class_to_index": {"NORMAL": 0, "PNEUMONIA": 1},
                    },
                    output_path,
                )

        print(f"Saved the best model to {output_path}")
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as error:
        print(f"Training error: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())