import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

try:
    from .data_loader import load_split_manifest
except ImportError:
    from data_loader import load_split_manifest


def plot_class_distribution(
    data: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Create a split-by-class image count bar chart."""
    required_columns = {"split", "label"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Data is missing required columns: {missing}")

    if data.empty:
        raise ValueError("Cannot visualize an empty dataset")

    counts = (
        data.groupby(["split", "label"], observed=True)
        .size()
        .unstack(fill_value=0)
    )
    counts = counts.reindex(index=["train", "val", "test"], fill_value=0)

    figure, axis = plt.subplots(figsize=(8, 5))
    counts.plot(kind="bar", ax=axis)

    axis.set_title("Chest X-Ray Images by Split and Class")
    axis.set_xlabel("Dataset split")
    axis.set_ylabel("Number of images")
    axis.tick_params(axis="x", rotation=0)
    axis.legend(title="Class")
    figure.tight_layout()

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)

    return destination


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize class distribution in the chest X-ray dataset."
    )
    parser.add_argument(
        "--output",
        default="figures/class_distribution.png",
        help="Path for the generated figure.",
    )
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    project_root = Path(__file__).resolve().parents[1]

    try:
        data = load_split_manifest(project_root)
        output_path = plot_class_distribution(data, project_root / arguments.output)
        print(f"Saved visualization to {output_path}")
        return 0
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
