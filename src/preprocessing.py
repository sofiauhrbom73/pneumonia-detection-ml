from pathlib import Path

from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset
import torchvision.transforms as transforms


CLASS_TO_INDEX = {"NORMAL": 0, "PNEUMONIA": 1}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VIT_MEAN = (0.5, 0.5, 0.5)
VIT_STD = (0.5, 0.5, 0.5)


def _build_transforms(
    image_size: int,
    training: bool,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
):
    augmentation = (
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
        ]
        if training else []
    )
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((image_size, image_size)),
            *augmentation,
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def get_train_transforms(image_size: int = 224):
    return _build_transforms(image_size, True, IMAGENET_MEAN, IMAGENET_STD)


def get_evaluation_transforms(image_size: int = 224):
    return _build_transforms(image_size, False, IMAGENET_MEAN, IMAGENET_STD)


def get_vit_train_transforms(image_size: int = 224):
    return _build_transforms(image_size, True, VIT_MEAN, VIT_STD)


def get_vit_evaluation_transforms(image_size: int = 224):
    return _build_transforms(image_size, False, VIT_MEAN, VIT_STD)


class ChestXRayDataset(Dataset):
    def __init__(self, data, project_root, split, transform=None):
        self.project_root = Path(project_root).resolve()
        self.transform = transform or get_evaluation_transforms()

        if "split" not in data.columns or "label" not in data.columns:
            raise ValueError("Dataset must contain 'split' and 'label' columns")

        self.data = data.loc[data["split"] == split].reset_index(drop=True)
        if self.data.empty:
            raise ValueError(f"No images found for split '{split}'")

        invalid_labels = set(self.data["label"]).difference(CLASS_TO_INDEX)
        if invalid_labels:
            raise ValueError(f"Invalid labels: {sorted(invalid_labels)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        image_path = self.project_root / row["image_path"]

        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                tensor = self.transform(image)
        except (FileNotFoundError, UnidentifiedImageError, OSError) as error:
            raise ValueError(f"Could not load image: {image_path}") from error

        label = CLASS_TO_INDEX[row["label"]]
        return tensor, label