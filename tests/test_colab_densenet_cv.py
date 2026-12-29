import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "colab_densenet_cv.ipynb"
pytestmark = pytest.mark.unit


def notebook_cells():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return {
        cell["id"]: "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    }


def test_training_is_disabled_without_explicit_opt_in():
    with pytest.raises(RuntimeError, match="Training is disabled"):
        exec(notebook_cells()["training"], {})


@pytest.mark.parametrize(
    ("verified", "loaders_verified", "message"),
    [(False, False, "image and fold verification"), (True, False, "fold loader checks")],
)
def test_training_requires_successful_checks(verified, loaders_verified, message):
    source = notebook_cells()["training"].replace("RUN_TRAINING = False", "RUN_TRAINING = True", 1)
    with pytest.raises(RuntimeError, match=message):
        exec(source, {"verified": verified, "loaders_verified": loaders_verified})


def test_failed_fold_verification_invalidates_previous_checks(tmp_path):
    fold_file = tmp_path / "folds.csv"
    fold_file.write_text("changed", encoding="utf-8")
    namespace = {
        "fold_file": fold_file,
        "expected_fold": "different",
        "hashlib": hashlib,
        "verified": True,
        "loaders_verified": True,
    }
    with pytest.raises(ValueError, match="Fold file changed"):
        exec(notebook_cells()["verify"], namespace)
    assert namespace["verified"] is False
    assert namespace["loaders_verified"] is False


def test_existing_modified_checkout_is_not_changed(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    existing = project / "keep.txt"
    existing.write_text("keep", encoding="utf-8")

    def check_output(command, **kwargs):
        if "rev-parse" in command:
            return "revision\n"
        return " M src/train_cv.py\n"

    namespace = {
        "project_root": project,
        "expected_revision": "revision",
        "subprocess": SimpleNamespace(check_output=check_output),
    }
    with pytest.raises(ValueError, match="clean, pinned revision"):
        exec(notebook_cells()["prepare"], namespace)
    assert existing.read_text(encoding="utf-8") == "keep"


def test_training_uses_approved_settings_and_streams_output(tmp_path, capsys):
    fold_file = tmp_path / "folds.csv"
    fold_file.write_text("folds", encoding="utf-8")
    calls = []

    class Process:
        stdout = ["Fold 1, epoch 1/5\n"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def wait(self):
            return 0

    def popen(command, **kwargs):
        calls.append((command, kwargs))
        return Process()

    def check_output(command, **kwargs):
        return "revision\n" if "rev-parse" in command else ""

    namespace = {
        "verified": True,
        "loaders_verified": True,
        "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
        "hashlib": hashlib,
        "fold_file": fold_file,
        "expected_fold": hashlib.sha256(fold_file.read_bytes()).hexdigest(),
        "project_root": tmp_path,
        "expected_revision": "revision",
        "subprocess": SimpleNamespace(
            check_output=check_output, Popen=popen, PIPE=-1, STDOUT=-2
        ),
        "sys": SimpleNamespace(executable="python"),
    }
    source = notebook_cells()["training"].replace("RUN_TRAINING = False", "RUN_TRAINING = True", 1)
    exec(source, namespace)
    command, kwargs = calls[0]
    assert command == [
        "python", "-u", "-m", "src.train_cv",
        "--fold-file", str(fold_file), "--output-dir", "models/cv_run_02",
        "--epochs", "5", "--batch-size", "16", "--learning-rate", "0.0001",
        "--seed", "42", "--weights", "imagenet",
    ]
    assert kwargs["cwd"] == tmp_path
    assert "Fold 1, epoch 1/5" in capsys.readouterr().out


def test_training_does_not_overwrite_existing_output(tmp_path):
    fold_file = tmp_path / "folds.csv"
    fold_file.write_text("folds", encoding="utf-8")
    output = tmp_path / "models" / "cv_run_02"
    output.mkdir(parents=True)
    checkpoint = output / "fold_1.pth"
    checkpoint.write_bytes(b"existing")

    def check_output(command, **kwargs):
        return "revision\n" if "rev-parse" in command else ""

    namespace = {
        "verified": True,
        "loaders_verified": True,
        "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
        "hashlib": hashlib,
        "fold_file": fold_file,
        "expected_fold": hashlib.sha256(fold_file.read_bytes()).hexdigest(),
        "project_root": tmp_path,
        "expected_revision": "revision",
        "subprocess": SimpleNamespace(check_output=check_output),
    }
    source = notebook_cells()["training"].replace("RUN_TRAINING = False", "RUN_TRAINING = True", 1)
    with pytest.raises(FileExistsError, match="already exists"):
        exec(source, namespace)
    assert checkpoint.read_bytes() == b"existing"


def test_notebook_code_cells_compile():
    for cell_id, source in notebook_cells().items():
        compile(source, cell_id, "exec")
