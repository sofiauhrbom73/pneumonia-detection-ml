from pathlib import Path

import pandas as pd
import pytest

from src.visualize_data import plot_class_distribution


def test_plot_class_distribution_creates_png(tmp_path):
    data = pd.DataFrame(
        {
            "split": ["train", "train", "test", "test"],
            "label": ["NORMAL", "PNEUMONIA", "NORMAL", "PNEUMONIA"],
        }
    )
    output_path = tmp_path / "class_distribution.png"

    saved_path = plot_class_distribution(data, output_path)

    assert saved_path == output_path
    assert saved_path.is_file()
    assert saved_path.stat().st_size > 0


def test_plot_class_distribution_rejects_empty_data(tmp_path):
    with pytest.raises(ValueError, match="empty dataset"):
        plot_class_distribution(pd.DataFrame(columns=["split", "label"]), tmp_path)


def test_plot_class_distribution_rejects_missing_columns(tmp_path):
    with pytest.raises(ValueError, match="required columns"):
        plot_class_distribution(pd.DataFrame({"label": ["NORMAL"]}), tmp_path)
