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

Run the needed cells with **Shift+Enter** or the notebook run button. Do not use **Run All**: the manifest-writing cell overwrites `data/splits.csv`. Its Markdown warning explains when it may be run.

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

## Audit the Current Dataset Splits

From the repository root, run the read-only audit:

```bash
python -m src.audit_splits
```

Add `--details` to list each matching group and its image paths:

```bash
python -m src.audit_splits --details
```

The audit checks file-content hashes and PNEUMONIA filename keys across the manifest's train, validation, and test splits. It reports invalid rows, missing files, duplicate paths, and unmatched PNEUMONIA filename patterns rather than silently dropping them. A completed command does not mean the splits are safe: review any reported overlaps. Filename keys do not verify patient identity, and this audit does not detect near-duplicate images or check whether images decode.

### Screen for Possible Near-Duplicates

Run the separate, read-only visual screening command:

```bash
python -m src.audit_near_duplicates
```

By default, it lists the five candidates with the smallest grayscale thumbnail differences. To see more ranked examples, use `--top 20`; `--details` prints every candidate in scan order. The `--max-distance` option adjusts the 64-bit visual-fingerprint threshold; its default is 2. Matching file-content hashes are excluded because the split audit above reports them separately.

These are uncalibrated screening candidates, not confirmed duplicates or patient matches. The thumbnail score is only a way to prioritize review; both false positives and missed near-duplicates are possible. Use test images only for the leakage audit, not model selection or tuning, and do not alter the test split or manifest based on this score alone.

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
=======
## Run Unit and Integration Tests Locally

From Git Bash or another Bash shell, run:

```bash
bash scripts/run_tests.sh
```

Run only unit tests:

```bash
python -m pytest tests -m "unit" -v
```

Run integration tests:

```bash
python -m pytest tests -m "integration" -v
```

API and client tests can use the `api` and `client` markers when those layers are implemented.

## Use the Real Dataset in Local Integration Tests

Place the downloaded chest X-ray dataset under `data/chest_xray/`. The existing `.gitignore` rule ignores `data/*`, so image files and nested dataset folders are not committed.

The real-dataset integration tests:

- Skip when `data/chest_xray/` is unavailable.
- Count JPEG and PNG images locally.
- Verify the expected train, validation, and test class folders.

They do not download the Kaggle dataset or require Kaggle credentials in GitHub Actions.

## Automatic GitHub Testing

The workflow in `.github/workflows/ci.yml` runs on pushes to `main` and pull requests.

It has separate stages for:

1. Unit tests.
2. Integration tests.
3. Optional deployment to Render after both test stages pass.

To enable Render deployment, add a GitHub repository secret named `RENDER_DEPLOY_HOOK_URL` containing the deploy hook for the Render service. Do not commit the deploy URL.

The deployment stage runs only for pushes to `main` and only when the secret is configured.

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
