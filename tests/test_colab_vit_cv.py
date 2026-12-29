import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "colab_vit_cv.ipynb"
pytestmark = pytest.mark.unit


def notebook_cells():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return {
        cell["id"]: "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    }


def test_training_requires_opt_in_and_verification():
    source = notebook_cells()["training"]
    with pytest.raises(RuntimeError, match="Training is disabled"):
        exec(source, {})
    enabled = source.replace("RUN_TRAINING = False", "RUN_TRAINING = True", 1)
    with pytest.raises(RuntimeError, match="verification first"):
        exec(enabled, {"verified": True, "loaders_verified": False})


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
    with pytest.raises(ValueError, match="fold file changed"):
        exec(notebook_cells()["verify"], namespace)
    assert namespace["verified"] is False
    assert namespace["loaders_verified"] is False


def test_training_uses_vit_settings_and_streams_output(tmp_path, capsys):
    fold_file = tmp_path / "folds.csv"
    fold_file.write_text("folds", encoding="utf-8")
    calls = []

    class Process:
        stdout = ["Fold 1, epoch 1/5\n"]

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
        "subprocess": SimpleNamespace(check_output=check_output, Popen=popen, PIPE=-1, STDOUT=-2),
        "sys": SimpleNamespace(executable="python"),
    }
    source = notebook_cells()["training"].replace("RUN_TRAINING = False", "RUN_TRAINING = True", 1)
    source = source.replace("'/content/vit_cv_run_02'", "'new-output'", 1)
    exec(source, namespace)
    command, kwargs = calls[0]
    assert command == [
        "python", "-u", "-m", "src.train_cv", "--model", "vit", "--weights", "imagenet",
        "--fold-file", str(fold_file), "--output-dir", "new-output", "--epochs", "5",
        "--batch-size", "16", "--learning-rate", "0.0001", "--seed", "42", "--progress",
    ]
    assert kwargs["cwd"] == tmp_path
    assert "Fold 1, epoch 1/5" in capsys.readouterr().out


def test_training_does_not_overwrite_existing_output(tmp_path):
    fold_file = tmp_path / "folds.csv"
    fold_file.write_text("folds", encoding="utf-8")
    output = tmp_path / "existing"
    output.mkdir()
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
    source = source.replace("'/content/vit_cv_run_02'", "'existing'", 1)
    with pytest.raises(FileExistsError, match="already exists"):
        exec(source, namespace)
    assert checkpoint.read_bytes() == b"existing"


def test_notebook_cells_and_subprocess_scripts_compile():
    for cell_id, source in notebook_cells().items():
        tree = ast.parse(source, filename=cell_id)
        compile(tree, cell_id, "exec")
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                if any(isinstance(target, ast.Name) and target.id.endswith("_code") for target in node.targets):
                    compile(node.value.value, cell_id, "exec")
