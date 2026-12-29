import importlib.metadata
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "colab_data_download.ipynb"
pytestmark = pytest.mark.unit


def notebook_cells():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return {
        cell["id"]: compile("".join(cell["source"]), cell["id"], "exec")
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    }


def test_download_and_inspect_layout_without_training(tmp_path, monkeypatch, capsys):
    root = tmp_path / "dataset"
    for split in ("train", "val", "test"):
        for label in ("NORMAL", "PNEUMONIA"):
            directory = root / split / label
            directory.mkdir(parents=True)
            (directory / "sample.jpg").touch()

    kagglehub = ModuleType("kagglehub")

    def download(handle):
        assert handle == "paultimothymooney/chest-xray-pneumonia"
        assert os.environ["KAGGLEHUB_CACHE"] == "/content/pneumonia-kaggle-cache"
        assert os.environ["DISABLE_COLAB_CACHE"] == "1"
        return str(root)

    kagglehub.dataset_download = download
    monkeypatch.setitem(sys.modules, "kagglehub", kagglehub)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "test-version")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=20 * 1024**3))
    monkeypatch.setenv("KAGGLEHUB_CACHE", "")
    monkeypatch.setenv("DISABLE_COLAB_CACHE", "")
    cells = notebook_cells()
    namespace = {}
    for name in ("environment", "download", "inspect"):
        exec(cells[name], namespace)

    assert namespace["candidates"] == [root]
    assert "test/PNEUMONIA: 1" in capsys.readouterr().out


def test_low_disk_space_stops_before_download(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=1))
    with pytest.raises(RuntimeError, match="Less than 10 GiB"):
        exec(notebook_cells()["environment"], {})


def test_unexpected_layout_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="No folder with the expected"):
        exec(notebook_cells()["inspect"], {"dataset_root": tmp_path})
