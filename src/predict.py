import argparse
from pathlib import Path

from PIL import Image, UnidentifiedImageError
import torch
from torch import nn
from torchvision import models

try:
    from .preprocessing import get_evaluation_transforms
except ImportError:
    from preprocessing import get_evaluation_transforms


INDEX_TO_CLASS = {0: "NORMAL", 1: "PNEUMONIA"}


def load_saved_model(model_path: str | Path, device):
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Saved model not found: {path}")

    try:
        checkpoint = torch.load(path, map_location=device)
        model_state = checkpoint["model_state_dict"]
    except (KeyError, RuntimeError, OSError) as error:
        raise ValueError(f"Invalid model checkpoint: {path}") from error

    model = models.densenet121(weights=None)
    model.classifier = nn.Linear(model.classifier.in_features, 2)

    try:
        model.load_state_dict(model_state)
    except RuntimeError as error:
        raise ValueError("Model weights do not match DenseNet121") from error

    model.to(device)
    model.eval()
    return model


def predict_image(model, image_path: str | Path, device):
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input image not found: {path}")

    try:
        with Image.open(path) as image:
            image_tensor = get_evaluation_transforms()(image.convert("RGB"))
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"Could not read input image: {path}") from error

    image_batch = image_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(image_batch)
        probabilities = torch.softmax(logits, dim=1)[0]

    predicted_index = int(torch.argmax(probabilities).item())
    confidence = float(probabilities[predicted_index].item())

    return {
        "predicted_class": INDEX_TO_CLASS[predicted_index],
        "confidence": confidence,
        "probabilities": {
            INDEX_TO_CLASS[index]: float(probabilities[index].item())
            for index in INDEX_TO_CLASS
        },
    }


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Classify one chest X-ray image with a saved model."
    )
    parser.add_argument("--image", required=True, help="Path to the input image.")
    parser.add_argument(
        "--model",
        default="models/densenet121.pth",
        help="Path to the saved model checkpoint.",
    )
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    project_root = Path(__file__).resolve().parents[1]

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_saved_model(project_root / arguments.model, device)
        image_path = project_root / arguments.image
        result = predict_image(model, image_path, device)

        print(f"Predicted class: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print("Class probabilities:")
        for label, probability in result["probabilities"].items():
            print(f"- {label}: {probability:.2%}")
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as error:
        print(f"Prediction error: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())