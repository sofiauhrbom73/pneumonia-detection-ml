# Startup Guide

This guide describes how to start the notebook and project components after completing the [Installation guide](INSTALLATION.md).

## Start Jupyter

Activate the virtual environment, then start Jupyter Notebook:

```bash
source .venv/Scripts/activate  # Windows Git Bash
```

```bash
jupyter notebook
```

Open `notebooks/data_exploration.ipynb` and select the project kernel named `Python (.venv)`.

## Run the Notebook

Run cells from top to bottom with **Shift+Enter** or the notebook run button.

The notebook is intended for:

- Loading and inspecting the chest X-ray dataset.
- Checking image counts and class distribution.
- Exploring image dimensions and sample images.
- Preparing for later preprocessing and model experiments.

## Run Project Scripts

The scripts in `src/` are planned components of the model workflow. They should be run from the repository root.

Example commands:

```bash
python src/train.py
python src/evaluate.py
python src/predict.py --image path/to/image.jpeg --model path/to/model.pth
```

Update these commands if script arguments or workflow names change as implementation progresses.

## Create a Data Visualization

Generate the class distribution figure:

```bash
python src/visualize_data.py
```

The chart is saved to `figures/class_distribution.png`.

## Train and Evaluate a Model

Train a DenseNet121 classifier and save the best validation-loss checkpoint:

```bash
python src/train.py --epochs 5 --batch-size 16
```

Evaluate the saved checkpoint on the test dataset:

```bash
python src/evaluate.py --model models/densenet121.pth
```

Predict one chest X-ray image:

```bash
python src/predict.py --image path/to/image.jpeg --model models/densenet121.pth
```

The prediction script prints the predicted class, confidence, and probabilities for both classes. Missing files, unreadable images, and invalid model checkpoints return a clear error.

## Run Setup Tests

Verify that required Python packages and project directories are available:

```bash
python -m pytest tests/test_setup.py -v
```

Dataset category tests are skipped when the Kaggle dataset is not present locally. The split CSV test does not require the image files.

## Check Test Coverage

Run the complete test suite with branch coverage and an HTML report:

```bash
python -m pytest tests -v --cov=src --cov-config=.coveragerc --cov-report=term-missing --cov-report=html
```

The terminal report identifies unexecuted source lines. The detailed HTML report is written to `htmlcov/index.html`.

## Stop the Application

Press `Ctrl+C` in the Jupyter terminal and confirm to stop the notebook server.

Deactivate the virtual environment when finished:

```bash
deactivate
```

## Troubleshooting

- If the virtual environment is missing, follow [Installation](INSTALLATION.md).
- If Jupyter cannot find the project environment, register the kernel as described in the installation guide.
- If a dataset is missing, verify that it is under `data/chest_xray/`.
- If imports fail, activate `.venv` and reinstall dependencies from the repository root.
