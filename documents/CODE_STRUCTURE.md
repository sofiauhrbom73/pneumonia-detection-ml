# Code Structure

The Python implementation is organized into modules with separate responsibilities.

## Source Modules

| Module | Responsibility |
|---|---|
| `src/data_loader.py` | Load and validate the dataset split manifest. |
| `src/preprocessing.py` | Create transforms and the PyTorch chest X-ray dataset. |
| `src/models.py` | Create DenseNet121, save checkpoints, and load checkpoints. |
| `src/metrics.py` | Calculate classification metrics. |
| `src/train.py` | Command-line training entry point and training loop. |
| `src/evaluate.py` | Command-line test evaluation and confusion-matrix output. |
| `src/predict.py` | Command-line prediction for one X-ray image. |
| `src/visualize_data.py` | Generate the class-distribution visualization. |

The `train.py`, `evaluate.py`, and `predict.py` files are primarily command-line entry points. Reusable model, checkpoint, dataset, preprocessing, and metric behavior is kept in separate modules.

## Shared Modules

`src/models.py` centralizes DenseNet121 construction and checkpoint handling so training, evaluation, and prediction use the same model setup.

`src/metrics.py` centralizes classification metric calculations so tests and evaluation use the same implementation.

`src/preprocessing.py` centralizes train and evaluation transforms.

## Test Coverage

Coverage is generated with pytest-cov and configured through `.coveragerc`.

Run:

```bash
python -m pytest tests -v --cov=src --cov-config=.coveragerc --cov-report=term-missing --cov-report=html
```

The terminal report lists the percentage covered and unexecuted lines. The HTML report is available at `htmlcov/index.html`.

Coverage data measures which source lines tests execute. It does not prove that an application is completely correct and does not by itself identify unused functions.

## Next Coverage Improvements

- Add tests for the training CLI with a small synthetic dataset.
- Test evaluation on synthetic labels and probabilities.
- Test `predict.py` checkpoint loading through the shared model module.
- Test model-saving failure and invalid-checkpoint branches.
- Test image dataset loading with temporary valid and invalid image files.
- Use the HTML report to identify important unexecuted branches.
