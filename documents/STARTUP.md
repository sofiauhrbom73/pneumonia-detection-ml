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

The repository includes DenseNet and ViT cross-validation workflows and older single-split training, test-evaluation, and prediction scripts. Run them from the repository root using the instructions below. One real-data cross-validation experiment has been completed for each model.

Complete the Phase 3 exit gate before full training. Do not evaluate the held-out test set until model and training settings have been selected without using test results and the selected approach has been retrained.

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

## Prepare Provisional Cross-Validation Folds

Download `cxr_kaggle_patient_map.csv` from version 2 of the [external mapping](https://www.kaggle.com/datasets/rajandasguptaml/kermany-chest-xray-oct-patient-ids-and-splits) by Rajan Das Gupta (CC BY 4.0), and place it in `data/`. From the repository root in Windows, run:

```bash
python -m src.create_cv_folds --mapping "data\cxr_kaggle_patient_map.csv"
```

On Colab or another Unix environment, use forward slashes in the file path. The command verifies the mapping file's SHA-256 checksum against the assessed version and checks local image pixels and metadata against it. It creates `data/cv_folds_mapped.csv` with three folds and seed 42, grouping connected mapped identifiers, identical files, and identical decoded grayscale pixels. It rejects unmapped training images, conflicting labels for identical images, and known groups crossing into test. Unmapped test images are counted and remain an unresolved limitation. The manifest, images, and original test set are unchanged; an existing output is never overwritten.

Each row contains an image path, label, validation fold, and group identifier. Both the mapping and fold file are ignored by Git; preserve them and record the printed scikit-learn version to reproduce an experiment, including when transferring the project to Colab. These folds are provisional: external identifiers are not verified patient records, 66 test images lack mapped identifiers, and near-duplicate and other Phase 3 risks remain. The DenseNet cross-validation workflow uses this file; the older single-split `src/train.py` does not.

The original `data/cv_folds.csv` and the command without `--mapping` are retained for historical comparison only: mapped identifiers cross those older folds. The audit and baseline default to the old file for compatibility, so specify the mapped file explicitly.

To screen the provisional fold boundaries and the test boundary, run:

```bash
python -m src.audit_near_duplicates --folds --fold-file "data\cv_folds_mapped.csv" --top 20
```

This validates the fold file's paths, labels, and fold numbers against the manifest, then reports exact-content groups separately from visual candidates. It only compares different folds or a fold with test; candidates in the same fold are not reported. The command does not modify the fold file, manifest, or images. Visual candidates are unconfirmed and the screen can miss near-duplicates; do not treat it as patient-level verification.

GitHub Actions runs tests on pull requests and pushes to `main`; its tests use synthetic data rather than the local X-ray dataset. Actual model training can later run locally or in Colab. Do not commit the dataset or credentials.

## Run the Provisional Baseline

After creating `data/cv_folds_mapped.csv`, run:

```bash
python -m src.evaluate_baseline --fold-file "data\cv_folds_mapped.csv"
```

For each fold, the baseline predicts the most common label in the other two folds. It reports balanced accuracy, accuracy, precision, recall, F1, and ROC-AUC for validation, plus the mean and population standard deviation across folds. NORMAL recall is also called specificity. It validates the fold file against the manifest and checks that manifest paths exist, but it does not read image pixels, evaluate test images, write results, or change data. Results remain provisional while leakage risks are unresolved.

## Prepare Loaders for One Fold

After placing the dataset, manifest, and saved mapped fold file under the project root, run the following Python from that root, locally or in a Colab notebook:

```python
from pathlib import Path
from src.fold_data import create_fold_loaders
from src.train import set_seed

set_seed(42)
train_loader, validation_loader = create_fold_loaders(
    project_root=Path.cwd(),
    fold_file=Path("data") / "cv_folds_mapped.csv",
    validation_fold=1,
    batch_size=16,
    shuffle_seed=42,
)
print(len(train_loader.dataset), len(validation_loader.dataset))
```

Choose validation fold 1, 2, or 3. The other two folds form training; the held-out test images are excluded. The loader strictly checks the manifest paths and fold assignments, including the saved `group_id` relationships. It does not independently reconstruct or verify the external identifiers, so use the preserved mapped fold file, not the older filename-based file. All manifest paths, including test paths, must exist, although the loaders do not decode or return test images.

By default, the training transform converts images to three-channel grayscale, resizes to 224 by 224, applies random horizontal flips and rotations, and normalizes with DenseNet's ImageNet statistics. Validation uses the same conversion, resize, and normalization without random augmentation. The loader's shuffle seed controls training order; set the random seeds separately, as above, for augmentation. Identical results across hardware and library versions are not guaranteed.

To prepare the same fold for ViT instead, add the `model="vit"` argument:

```python
train_loader, validation_loader = create_fold_loaders(
    project_root=Path.cwd(),
    fold_file=Path("data") / "cv_folds_mapped.csv",
    validation_fold=1,
    batch_size=16,
    shuffle_seed=42,
    model="vit",
)
```

ViT loaders use the same grayscale conversion, resize, and training-only augmentation, but normalize with mean and standard deviation `[0.5, 0.5, 0.5]`. Pixels are already scaled and normalized; do not apply the Hugging Face image processor's rescaling and normalization a second time. Sampled batches from all three folds and synthetic model checks, including a pretrained GPU forward pass, have passed; one real-data ViT cross-validation run has also completed.

This only prepares loaders. The cross-validation workflow selects the appropriate option for each model; `src/train.py` still uses the original single split.

A manual Colab check loaded one training and one validation batch from each saved fold; see [WORKFLOW.md](WORKFLOW.md) for the reported results. It did not train a model or evaluate test images.

## Synthetic Training Smoke Test

Run this from the project root locally or in a Colab environment with the project dependencies installed:

```bash
python -m pytest tests -k synthetic_cv_training_checkpoint_and_prediction -q
```

The test uses synthetic images, a randomly initialized DenseNet, reduced 64-by-64 preprocessing, and one epoch per fold. It checks all three folds, checkpoint saving and loading, validation, and single-image prediction. It does not evaluate the held-out test images, download pretrained weights, or produce meaningful model results. It has passed locally in a CPU Colab runtime; see `WORKFLOW.md` for the recorded environment.

For Colab, open [colab_smoke_test.ipynb](../notebooks/colab_smoke_test.ipynb) using the [Colab link](https://colab.research.google.com/github/sofiauhrbom73/pneumonia-detection-ml/blob/main/notebooks/colab_smoke_test.ipynb) and run its cells in order. It finds or clones the public repository, checks the environment, and runs the same synthetic test. It does not mount Drive or upload the dataset. Record the displayed revision, package versions, device availability, and result; an existing checkout is not updated automatically. Colab runs code on Google's servers, so share only files you are permitted to use there.

## Download the Dataset to Temporary Colab Storage

Open [colab_data_download.ipynb](../notebooks/colab_data_download.ipynb) using the [Colab link](https://colab.research.google.com/github/sofiauhrbom73/pneumonia-detection-ml/blob/main/notebooks/colab_data_download.ipynb) and run its cells in order. It checks free space, downloads the public Kaggle dataset into temporary runtime storage, and reports candidate folder layouts and image counts. It does not mount Drive, transfer local files, prepare the saved folds, or start training. Download and extraction may require several gigabytes; all runtime files can disappear when the runtime is reset.

Record the downloaded version/path and counts. Before training, preserve the existing mapped fold file, arrange the images under the project, and verify the image contents against the assessed mapping; matching names and counts are not enough. Complete the Phase 3 exit gate and keep the held-out test set unchanged. When training is eventually run, download all checkpoints and `results.json` before the runtime resets.

One temporary Colab runtime has passed a separate manual image and saved-fold check; see [WORKFLOW.md](WORKFLOW.md) for the reported counts and limitations. The download notebook alone does not perform that verification. Runtime data and the uploaded fold file must be prepared and verified again after a reset.

## Recreate the Colab DenseNet Setup

Open [colab_densenet_cv.ipynb](../notebooks/colab_densenet_cv.ipynb) using the [Colab link](https://colab.research.google.com/github/sofiauhrbom73/pneumonia-detection-ml/blob/main/notebooks/colab_densenet_cv.ipynb). It preserves the saved fold file, downloads the pinned datasets, checks the images and fold groups, samples loaders, and provides GPU smoke checks. It pins the revision used for the first DenseNet experiment rather than automatically using current code.

The real-data training cell is disabled until explicitly edited. Choose a new output directory; an existing checkout or dataset is never overwritten, and interrupted cross-validation cannot resume. Download the checkpoints and results before the runtime resets. This notebook does not train ViT or establish patient independence.

## DenseNet Cross-Validation

The Phase 3 exit gate has been reviewed for the approved educational experiment; see [WORKFLOW.md](WORKFLOW.md#phase-3-exit-gate-pre-training-validation) for the residual limitations and completed first run. The following command is an example for Windows. Use a new output directory for each experiment:

```bash
python -m src.train_cv --fold-file "data\cv_folds_mapped.csv" --output-dir "models\cv_run_01"
```

For Colab or another Unix environment, use forward slashes in paths. The default uses ImageNet-1K V1 DenseNet121 weights, five epochs, batch size 16, learning rate 0.0001, and seed 42. The first run may download weights. To compare random initialization later, use `--weights random` with a different output directory and record it as a separate experiment.

Each fold starts a new model and optimizer, trains on the other folds, and evaluates its validation fold. The final epoch is saved for each fold; validation scores are not used to select the best epoch. The program writes three checkpoints and `results.json` with per-epoch losses and metrics, per-fold results, their mean and population standard deviation, settings, preprocessing, package versions, and manifest and fold-file checksums. It does not recheck image contents against the mapping, so preserve the dataset used to generate the folds. An existing output directory is never overwritten. An interrupted or failed run may leave an incomplete directory; use a new directory when retrying.

The current preprocessing resizes directly to 224 by 224 and uses ImageNet normalization; it does not use Torchvision's standard resize-and-center-crop inference preset. Document this difference when interpreting results. The ignored checkpoints, results, mapping, and fold file should be preserved outside Git. Test images are not evaluated by this command. One real-data DenseNet cross-validation run has been completed; see [WORKFLOW.md](WORKFLOW.md) and [MODEL_RESEARCH.md](MODEL_RESEARCH.md#initial-densenet-cross-validation). Final retraining is still outstanding.

## ViT Cross-Validation

The same workflow can use the ViT option and the saved mapped folds. After verifying the dataset and reviewing experiment settings, an example for Windows is:

```bash
python -m src.train_cv --model vit --fold-file "data\cv_folds_mapped.csv" --output-dir "models\vit_cv_run_02" --progress
```

For Colab, use forward slashes. The default loads `google/vit-base-patch16-224` at revision `3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3`, replaces its ImageNet classifier with a new two-class head, and trains all parameters. The first run may download approximately 346 MB of pretrained weights. The default epochs, batch size, learning rate, seed, optimizer, final-epoch checkpoint selection, and metrics match the DenseNet workflow; GPU memory requirements and appropriate settings may differ. The report also records the pretrained revision and Transformers version.

The optional `--progress` flag works for both ViT and DenseNet. It prints an initial message, then batch progress across all training and validation folds about every 30 seconds, plus the first and final batches. The remaining-time estimate uses the average time per completed batch and can be inaccurate, especially early on or when training and validation speeds differ. It estimates remaining batches, not final checkpoint or report writing. A single slow batch can delay an update. Use unbuffered Python output (`python -u`) and stream subprocess output when running from a notebook.

The workflow uses the ViT preprocessing described above, not the Hugging Face image processor on already-normalized tensors. ViT checkpoints include their model configuration and can be loaded without another pretrained download using `src.vit_model.load_vit_checkpoint`. They are not compatible with the older DenseNet-only `src/predict.py` and `src/evaluate.py`; don't use those scripts with ViT checkpoints. As with DenseNet, each fold checkpoint is not a final retrained model, and interrupted cross-validation cannot resume.

The reusable [ViT Colab notebook](../notebooks/colab_vit_cv.ipynb) ([open in Colab after merge](https://colab.research.google.com/github/sofiauhrbom73/pneumonia-detection-ml/blob/main/notebooks/colab_vit_cv.ipynb)) pins the revision used for the first ViT experiment and includes setup, verification, synthetic checks, optional training, and output hashes. Training is disabled until explicitly enabled; use a new output directory and download results before a runtime reset. The older DenseNet notebook cannot run ViT. See [MODEL_RESEARCH.md](MODEL_RESEARCH.md#initial-vit-cross-validation) for the initial ViT results.

## Compare Validation Results

The saved reports can produce a CSV of per-fold scores, means and population standard deviations, along with metric, fold, loss, and epoch-history diagrams in PNG and Mermaid Markdown. The Mermaid charts use `xychart-beta` and require a compatible renderer; use the PNGs if it is unsupported. No model or image is loaded for this report-only command:

```bash
python -m src.compare_cv --densenet-dir "models\cv_run_01" --vit-dir "models\vit_cv_run_01" --output-dir "figures\cv_comparison_02"
```

Choose a new output directory; existing directories are not overwritten. The CSV retains full precision. Loss plots use independent vertical scales. These are preliminary validation results from one run per model, not test results; see [MODEL_RESEARCH.md](MODEL_RESEARCH.md#initial-vit-cross-validation) for limitations.

To additionally create per-fold and pooled confusion matrices and pooled out-of-fold ROC curves, add `--validation-inference`, `--project-root`, and `--fold-file`. This reloads the three trusted checkpoints for each model and reads only their assigned validation images, not test images. It verifies the fold and manifest hashes, selected epochs, validation counts, and reproduced metrics against the reports. Different software or hardware may result in a metric mismatch; stop and investigate rather than treating a failed run as verified. Never load untrusted checkpoints. A pooled curve combines predictions from three distinct fold models; its AUC is not the mean of the three fold AUCs.

For example, from a Colab checkout containing `src.compare_cv`, if the original temporary directories still exist:

```bash
python -u -m src.compare_cv --densenet-dir /content/pneumonia-detection-ml/models/cv_run_01 --vit-dir /content/vit_cv_run_01 --project-root /content/pneumonia-vit --fold-file /content/cv_folds_mapped.csv --output-dir /content/cv_comparison_01 --validation-inference --device cuda
```

First verify the checkpoint and report hashes against the saved original copies and confirm the runtime, checkout, data, and GPU are still available. A reset removes temporary Colab files. Download generated outputs before resetting the runtime. If a run fails, its output directory may be incomplete; use a new directory when retrying.

## Train and Evaluate a Model

The following commands describe the older single-split implementation, not the planned cross-validation comparison. Do not start full training until the Phase 3 exit gate is complete. Test evaluation must wait until the approach and settings are selected without consulting test results and the selected model has been retrained.

Train a DenseNet121 classifier and save the best validation-loss checkpoint:

```bash
python src/train.py --epochs 5 --batch-size 16
```

Only after model selection and retraining, evaluate the selected compatible checkpoint on the test dataset:

```bash
python src/evaluate.py --model path/to/selected_retrained_model.pth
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
