# Project Workflow

This document describes the development process, working methodology, and development roadmap for the Pneumonia Detection – Machine Learning project.

The project is developed incrementally. Each task is planned, implemented, verified, documented, and committed to GitHub before moving on to the next step.

## 1. Working Method

The project follows an iterative and structured development process.

Each task follows these steps:

1. **Define the objective** – Understand what needs to be accomplished.
2. **Plan the implementation** – Identify the required tools, libraries, and approach.
3. **Implement** – Write code and perform the necessary tasks.
4. **Verify** – Test the result and check that it works as expected.
5. **Document** – Record relevant findings, decisions, and results.
6. **Commit** – Save completed work to Git using a descriptive commit message.
7. **Push** – Upload changes to the GitHub repository.

Work is performed one step at a time. Each step should be understood and verified before proceeding.

## 2. Project Strategy and Development Roadmap

The project starts with a small, well-defined dataset and gradually expands the scope.

The initial objective is to develop and compare two deep learning models using the Kaggle Chest X-Ray Images (Pneumonia) dataset. Once the initial models have been trained and evaluated, larger datasets and further experiments will be investigated.

### Phase 1 – Project Setup

**Objective:** Establish a working development environment and project structure.

Tasks:
- Create the GitHub repository.
- Establish the project directory structure.
- Configure `.gitignore`.
- Create a Python virtual environment.
- Install project dependencies.
- Verify the Python and ML environment.
- Document installation instructions.

**Status:** Completed.

### Phase 2 – Dataset Acquisition and Exploration

**Objective:** Download, inspect, and understand the chest X-ray dataset.

Tasks:
- Download the Chest X-Ray Images (Pneumonia) dataset from Kaggle.
- Organize the dataset in the `data/` directory.
- Inspect the directory structure.
- Count images in each category.
- Examine class distribution (NORMAL and PNEUMONIA).
- Check image dimensions and formats.
- Identify potential data quality issues.
- Investigate filename patterns and possible identifier overlap.
- Visualize representative images.
- Document observations and limitations.

**Deliverables:**
- `notebooks/data_exploration.ipynb`
- `DATASET_ANALYSIS.md`
- `DATASET_RESEARCH.md`

**Status:** Dataset acquisition and initial exploration completed. Further preprocessing and validation remain.

### Phase 3 – Data Preparation and Preprocessing

**Objective:** Prepare the dataset for machine learning.

Tasks:
- Inspect and validate image data.
- Define reproducible cross-validation folds within the original training dataset.
- Preserve the original test dataset for final evaluation.
- Apply appropriate image transformations.
- Prepare data loaders for training, validation, and testing.
- Document shared preprocessing and model-specific differences.
- Check for potential data leakage.
- Document preprocessing decisions.

**Planned model-selection strategy:** Use the original training dataset for cross-validation and keep the original test dataset separate and unchanged. Each fold uses a different part of the training data for validation; every candidate uses the same fold assignments. The existing manifest's single 80/20 train/validation split is a preliminary implementation, not the planned cross-validation workflow.

Choose and document the number of folds, random seed, grouping approach, and fold assignments before comparing models. Use verified patient groups if available; investigate filename-derived groups and duplicate images as possible leakage risks. Where reliable grouping is not possible, document the limitation rather than claiming patient-level separation.

Provisional grouped fold assignments can be created using the assessed external mapping as described in `STARTUP.md`. Fold-aware loaders and the DenseNet cross-validation workflow use one saved fold for validation and the other two for training. Do not overwrite the current manifest. Near-duplicate screens, the decision on residual risk, and the final exit-gate review are documented below.

The mapped fold generator combines the manifest's train and validation entries, uses three folds and seed 42, and keeps connected external identifiers, identical files, and identical decoded grayscale images together. It checks the mapping against local pixels, rejects known groups crossing into test and unmapped training images, writes `data/cv_folds_mapped.csv`, and refuses to overwrite an existing output. The original filename-based `data/cv_folds.csv` remains for historical comparison and has known mapped-identifier overlaps.

An external identifier mapping associated 737 groups with images in multiple original provisional folds. The newly generated mapped folds have no mapped identifier groups crossing folds, and the baseline has been re-run on them. Local pixel checks matched the mapping, but its identifiers have not been independently verified against patient records, and 66 test images were unmatched. A visual screen found candidate fold-image pairs for 40 of those images; a separate correlation screen compared all 66 with every fold image. Neither method establishes or rules out duplicates or patient overlap. Keep the original test set unchanged. See `DATASET_ANALYSIS.md` for the results and limitations.

The fold-aware loaders provide 224-by-224 grayscale-to-three-channel transforms, with random flips and rotations only in training and deterministic validation preprocessing. The default uses DenseNet's ImageNet normalization; the ViT loader option uses the selected checkpoint's normalization. Direct resizing differs from DenseNet's standard resize-and-center-crop inference preset. ViT loaders and synthetic model checks have been run locally and in Colab, as recorded below, followed by one real-data ViT run. See [MODEL_RESEARCH.md](MODEL_RESEARCH.md#preprocessing-comparison). A synthetic DenseNet training/checkpoint/prediction smoke test passed locally and in Colab; it uses reduced image size and random weights. That smoke test did not validate the pretrained-weight download.

On 2026-12-29, the synthetic Colab smoke test passed (`1 passed` in 8.82 seconds) at Git revision `ba9033828b9daef663686f1ead54eeda0961496a`. The runtime reported Python 3.13.18, PyTorch 2.14.1+cpu, Torchvision 0.29.1+cpu, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, Pillow 13.0.0, pytest 9.2.0, and no CUDA device. This did not use the real dataset or pretrained weights and is not a model result. Colab's scikit-learn version differs from the version used to generate the saved folds; preserve those assignments rather than silently regenerating them.

On 2026-12-29, the [Colab data-download notebook](../notebooks/colab_data_download.ipynb) downloaded Kaggle dataset version 2 to temporary runtime storage using kagglehub 1.0.3. The selected image folder contained 5,216 training, 16 original validation, and 624 test images. The original 16 validation images are not in the project manifest. Additional folder candidates included a `__MACOSX` directory and a nested folder; these were not used.

The user then reported passing separate manual Colab checks against the assessed version 2 mapping: all 5,840 manifest images matched its decoded-grayscale pixel digests and dimensions, and all 5,216 preserved fold assignments matched the reconstructed groups without a group crossing folds. The mapping and uploaded fold file matched their expected SHA-256 checksums. The existing verifier computed a temporary fold proposal in memory; its fold numbers were discarded and the saved assignments were not changed. The Git revision and package versions for this data check were not recorded. No model was trained and the original test split was not changed.

On 2026-12-29, a separate manual Colab loader check passed at Git revision `3d99b7f6b773956d8240100804ece5a729e9c247`. The runtime reported Python 3.13.18, PyTorch 2.14.1+cpu, Torchvision 0.29.1+cpu, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, Pillow 13.0.0, and no CUDA device. Fold 1 had 3,477 training and 1,739 validation images; fold 2 had 3,478 and 1,738; fold 3 had 3,477 and 1,739. One batch of four training and four validation images per fold passed shape, finite-value, and label checks. The saved training and validation paths did not overlap each other or the test paths. This sampled loader check did not train a model, evaluate test images, or validate every transformed image.

On 2026-12-29, the user reported a separate Colab check that downloaded and loaded Torchvision's DenseNet121 ImageNet-1K V1 weights and produced a finite `(1, 2)` output from a synthetic input. CUDA was unavailable. The project's replacement two-class classifier was newly initialized; no training or real-image evaluation was performed. The runtime's Git revision was not reported for this check. The downloaded weights are cached in temporary runtime storage and are not a trained project checkpoint.

On 2026-12-29, the complete local test suite passed at Git revision `46fe328ed5bfcc4c98c90d2778cb8e83e44c9e73` on Windows with Python 3.14.7 and pytest 9.2.0: 116 passed and 2 skipped in 39.30 seconds. The skips are placeholders for an HTTP API and a prediction client that do not yet exist. The suite includes the synthetic cross-validation smoke test; it did not train or evaluate a model on the real dataset.

After the ViT preprocessing changes, the full local suite passed again on 2026-12-29 at Git revision `368c4c3b821163a6664b77e2a494b4c904890d1a`: 120 passed and the same 2 placeholders skipped in 34.57 seconds. This included the synthetic DenseNet smoke test, not real-data model training or evaluation.

On 2026-12-29, the user selected a GPU Colab runtime and reported PyTorch 2.14.1+cu130, CUDA version 13.0, `CUDA available: True`, and a Tesla T4 GPU. This check reported device availability only; it did not run a GPU computation or verify that files from the previous temporary runtime were still present.

In the replacement GPU runtime, the user reported that the uploaded saved fold file and version 2 mapping matched their expected checksums. The image and group check passed for 5,840 manifest images and 5,216 saved fold assignments; 66 test images remained without mapped identifiers. The saved folds were not changed. At Git revision `368c4c3b821163a6664b77e2a494b4c904890d1a`, one training and one validation batch of four images passed checks for each fold, with 3,477/1,739, 3,478/1,738, and 3,477/1,739 training/validation images respectively. The runtime reported Python 3.13.18, PyTorch 2.14.1+cu130, Torchvision 0.29.1+cu130, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, and Pillow 13.0.0.

The user also reported a successful synthetic GPU forward pass with pretrained DenseNet121 weights and output shape `(1, 2)`, followed by a zero exit status for the synthetic cross-validation training, checkpoint, validation, and prediction test on the Tesla T4. The test uses random weights and synthetic images. These checks did not train on the real dataset or evaluate the test set.

These checks do not prove byte-for-byte identity with the local files, verified patient separation, or the absence of near-duplicates. Sixty-six test images still lack mapped identifiers; see [STARTUP.md](STARTUP.md) and `DATASET_ANALYSIS.md`.

The project owner chose to continue preparing the educational experiment with these limitations disclosed, rather than claiming that leakage has been ruled out. The original test set and provisional folds remain unchanged; test results must not guide model or hyperparameter selection. The initial risk decision did not by itself complete the pre-training checks.

**Deliverables:**
- Preserved test-set definition and reproducible, documented training-fold assignments.
- Prepared datasets and documented preprocessing workflow.

#### Phase 3 Exit Gate: Pre-training Validation

Do not begin full model training until these checks are complete and their results are recorded:

- Confirm every manifest row has an allowed label and split, and every listed image path resolves to a readable image.
- Reconcile manifest counts with the files on disk, broken down by split and class. Record missing, corrupt, duplicate, or unexpected images.
- Keep the original test split unchanged. Create validation folds only from the training data, and do not use test results to select models, thresholds, or hyperparameters.
- Check for exact and near-duplicate images across splits.
- Check for group overlap between each fold's training and validation portions and against test. Use verified patient identifiers when available. Filename-derived keys are only a proxy; record their construction and limitations, and do not describe them as proof of patient-level separation.
- If an overlap is found, resolve it by rebuilding the affected split from the training data where possible. If reliable grouping is not possible, document the unresolved risk before interpreting model results.
- Document preprocessing for each model, including any required differences in pretrained-weight inputs. Use deterministic validation and test preprocessing; apply random augmentation only to training images.
- Run the automated tests, then perform a small end-to-end smoke test that verifies training, checkpoint saving/loading, evaluation, and single-image prediction. Do not treat smoke-test metrics as model results.
- Record the data source/version, split method and seed, class counts, preprocessing, model configuration, and any unresolved limitations.
- Reconcile the README and startup instructions with what is implemented and what has actually been run. Distinguish implemented code from completed experiments and measured results.

**Evidence review, 2026-12-29:**

| Checklist area | Recorded evidence |
|---|---|
| Manifest and files | [Dataset analysis](DATASET_ANALYSIS.md#manifest-and-split-audit) records allowed labels and splits, class counts, file reconciliation, and decoding of all 5,840 manifest images. The 16 original validation images are intentionally excluded. |
| Test separation and groups | The saved three folds contain the 5,216 original training images; the 624 test images remain outside them. Known identifier, exact-file, and grayscale groups were checked across folds and against test. The unmatched test identifiers prevent a complete identifier-based check. |
| Duplicates and residual risk | Exact and visual screens and the owner's decision are recorded in [Dataset analysis](DATASET_ANALYSIS.md#mapped-identifier-folds). Visual candidates are unconfirmed, and the external identifiers are not verified patient records. |
| Preprocessing and configuration | [Model research](MODEL_RESEARCH.md#preprocessing-comparison) records the DenseNet and ViT preprocessing. [Startup](STARTUP.md#densenet-cross-validation) records the implemented DenseNet defaults. At this review, the ViT training workflow was not yet implemented. |
| Tests and smoke checks | The local suite and synthetic Colab CPU and GPU checks are recorded above. The smoke tests are not real-data model results. |
| Documentation | The README distinguishes implemented workflows from completed experiments; [Startup](STARTUP.md) separates cross-validation from older single-split commands and reserves test evaluation until after selection and retraining. |

On 2026-12-29, after reviewing this evidence and the remaining limitations, the project owner approved closing the Phase 3 gate for the educational experiment. This is not a finding of patient independence or leakage-free data. The original test set remains unchanged and must not guide model, threshold, or hyperparameter selection.

The approved first experiment is DenseNet121 with ImageNet-1K V1 starting weights, all parameters trainable, three saved mapped folds, five epochs per fold, batch size 16, Adam with learning rate 0.0001, and seed 42. Each fold starts a new model and optimizer, and its final-epoch checkpoint is saved. The documented DenseNet preprocessing and balanced accuracy apply; the held-out test set is not evaluated. This configuration is an initial experiment, not evidence that these settings are optimal.

At the time of approval, full training had not begun. Temporary Colab files can disappear on reset, and the cross-validation script cannot resume an interrupted run. Preserve the saved folds, download completed fold checkpoints when possible, and download `results.json` after all folds finish.

**Remaining leakage limitation:** The original manifest's train/validation split had 270 shared filename-derived keys and 9 shared exact-file groups; the newer mapped folds group known identifier, exact-file, and grayscale-pixel matches. Visual candidates remain unconfirmed, external identifiers are not verified patient records, and 66 test images lack mapped identifiers. The documented risk decision does not prove patient separation. Preserve the test set and disclose these limitations when reporting results; see `DATASET_ANALYSIS.md`.

### Phase 4 – Model Development

**Objective:** Train and evaluate two different deep learning architectures.

Planned architectures:

1. **DenseNet121** – A pre-trained convolutional neural network (CNN) using transfer learning.
2. **Vision Transformer (ViT)** – A pre-trained transformer-based image classification model using transfer learning.

Tasks:
- Load pre-trained models.
- Adapt classification layers for the two target classes.
- Use balanced accuracy as the primary selection metric and calculate it consistently for every candidate. Also report pneumonia recall and the other documented metrics.
- Train and validate both models on the same cross-validation folds, starting each fold with fresh model and optimizer state.
- Include a majority-class baseline, determined from each fold's training portion, and evaluate it on the same validation folds and metrics.
- Record per-fold results and summarize their variation, as well as mean performance.
- Select the approach and training settings from cross-validation results, without consulting test results.
- Retrain the selected model on the available training data using the chosen settings and save its weights.
- Document training configurations and decisions.

Both models and the baseline use the same documented folds and metrics. Initial DenseNet and ViT cross-validation experiments and a provisional majority-class baseline have been evaluated on the mapped folds. The original training script still uses a single train/validation split.

The cross-validation command can optionally report batch progress and an approximate remaining time with `--progress`; see [STARTUP.md](STARTUP.md#vit-cross-validation). The estimate is not a guarantee of completion time, and an interrupted run still cannot resume.

On 2026-12-29, the user prepared a separate Colab ViT checkout and reported that its copied images passed the mapping check: 5,840 manifest images and 5,216 saved fold assignments were verified, with 66 test images still lacking mapped identifiers. The checkout was then updated from revision `6bba3af2cd8d968737c4e59085c6fe53d52f3450` to `3b557c6863d36b1c56e8b65c47c4345fcff5d117` for progress reporting without changing the saved folds or images.

At revision `3b557c6863d36b1c56e8b65c47c4345fcff5d117`, the user reported seven passing ViT tests on a Tesla T4 with one pytest assertion-rewrite warning. The pinned pretrained ViT weights loaded and produced a finite `(1, 2)` output from synthetic input on the GPU. A separate synthetic training step at batch size 16 completed forward and backward passes and an Adam update, with 2.15 GiB peak **allocated** GPU memory. This is not a guarantee that a complete run will fit; it is not total or reserved GPU memory.

The user also reported that one training and one validation batch of four images passed shape, finite-value, label, and ViT normalization checks for each saved fold. The runtime reported Python 3.13.18, PyTorch 2.14.1+cu130, Torchvision 0.29.1+cu130, Transformers 5.24.1, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, and Pillow 13.0.0. The synthetic tests saved temporary checkpoints, but these checks did not train on the real dataset, save a real-data ViT checkpoint, or evaluate test images. The sampled loader check does not validate every transformed image.

On 2026-12-29, the approved DenseNet experiment completed in Colab on a Tesla T4 at Git revision `368c4c3b821163a6664b77e2a494b4c904890d1a`. The report records CUDA, ImageNet-1K V1 starting weights, five epochs per fold, batch size 16, Adam with learning rate 0.0001, and seed 42. The saved fold and manifest checksums matched the verified files. The three final-epoch checkpoints and `results.json` were downloaded and their project copies matched the downloads. Checkpoint metadata and nonempty model state were checked locally. The elapsed time was not recorded by the training script.

The mean validation balanced accuracy was 0.9835, with a population standard deviation of 0.0070 across three folds. These are preliminary cross-validation results, not test results; possible leakage and unverified patient independence remain important limitations. See [MODEL_RESEARCH.md](MODEL_RESEARCH.md#initial-densenet-cross-validation) for the per-fold results. No held-out test evaluation or final-model retraining was performed.

On 2026-12-29, the approved ViT experiment completed on a Tesla T4 at revision `3b557c6863d36b1c56e8b65c47c4345fcff5d117`, using the same saved folds and manifest, five epochs per fold, batch size 16, Adam at 0.0001, seed 42, and final-epoch checkpoints. The three checkpoints and `results.json` were downloaded; both downloaded and local project copies matched the Colab SHA-256 hashes. Mean validation balanced accuracy was 0.9573 with population standard deviation 0.0196. See [MODEL_RESEARCH.md](MODEL_RESEARCH.md#initial-vit-cross-validation) for per-fold results and comparison. No test images were evaluated, and no final model was selected or retrained.

The local development environment will be used for data exploration, implementation, and testing. Google Colab may be used for computationally intensive model training, depending on available hardware and resources.

**Deliverable:** Cross-validation comparison and a retrained selected model.

### Phase 5 – Model Evaluation and Comparison

**Objective:** Compare model performance and understand their strengths and weaknesses.

Tasks:
- After model selection, evaluate the retrained selected model and the baseline on the same original test dataset.
- Calculate accuracy, precision, recall, F1-score, and ROC-AUC.
- Generate confusion matrices.
- Examine false positives and false negatives.
- Report the cross-validation comparison alongside the final test results; do not use test results to select or tune a model.
- Discuss results and limitations.

**Deliverable:** Model comparison and evaluation report.

### Phase 6 – Explainability

**Objective:** Investigate how the models make predictions.

Tasks:
- Apply Grad-CAM to visualize relevant image regions for DenseNet121.
- Investigate suitable attribution or attention visualization methods for ViT.
- Examine examples of correct and incorrect predictions.
- Discuss the usefulness and limitations of explainability methods.

**Deliverable:** Explainability visualizations and analysis.

### Phase 7 – Prediction Program

**Objective:** Create a separate program that can load a trained model and classify new chest X-ray images.

Tasks:
- Load a saved model.
- Load and preprocess an input image.
- Generate a prediction.
- Display the predicted class and confidence score.
- Handle invalid input and errors.
- Test the program using previously unseen images.

**Deliverable:** A standalone prediction program in `src/`.

### Phase 8 – Extended Dataset Research

**Objective:** Investigate larger and more diverse chest X-ray datasets after completing the initial model development.

Potential dataset:
- NIH ChestX-ray14.

Research areas:
- Larger and more diverse patient populations.
- Additional diagnostic categories.
- Availability of demographic metadata, such as age and sex.
- Dataset characteristics and label quality.
- Differences between data sources.
- Potential domain shift and generalisation challenges.

The larger dataset may initially be used for external evaluation. Combining datasets or further fine-tuning models will only be considered after investigating label compatibility, image characteristics, and data quality.

**Deliverable:** Extended dataset research and, where feasible, additional model evaluation.

### Phase 9 – Final Documentation and Reflection

**Objective:** Present the complete project and reflect on its results.

Tasks:
- Update the project README.
- Document the model architectures and training process.
- Present evaluation results.
- Discuss limitations, bias, and ethical considerations.
- Reflect on errors and possible improvements.
- Ensure that installation and execution instructions are complete.

**Deliverable:** Completed GitHub repository and final project report.

## 3. Version Control and Git Workflow

Git is used to track changes throughout the project.

Recommended workflow:

1. Make changes locally.
2. Review modified files.
3. Test the changes.
4. Stage relevant files.
5. Commit with a descriptive message.
6. Push changes to GitHub.

Example:

```bash
git status
git add <file>
git commit -m "Add dataset exploration notebook"
git push
```

Use descriptive commit messages that explain the purpose of each change.

Large datasets, temporary files, virtual environments, and trained model weights should not be committed to GitHub.

## 4. Documentation Principles

Documentation is maintained throughout the project rather than written only at the end.

The following should be documented:
- Technical decisions and their rationale.
- Dataset characteristics and limitations.
- Data preparation and preprocessing.
- Dataset split definitions and random seeds.
- Model configurations and training decisions.
- Evaluation results and observations.
- Problems encountered and how they were resolved.
- Ethical considerations and project limitations.

All project documentation, code comments, and commit messages should be written in English.

## 5. Project Quality and Verification

Before considering a phase complete:
- Verify that the implementation works.
- Review the results.
- Check that the code and documentation are consistent.
- Record important findings.
- Commit and push the completed work.

## 6. Experimental Reproducibility

Both model architectures and the baseline will use the same documented cross-validation folds and evaluation methodology.

To make experiments reproducible, record:
- Dataset and test-set definitions, cross-validation fold assignments, and grouping assumptions.
- Random seeds.
- Image preprocessing settings.
- Model architectures and pre-trained weight versions.
- Training configurations and hyperparameters.
- Selection metric, per-fold results, summary statistics, and final test results.

The current single-split definition is stored in `data/splits.csv`; the separately generated mapped fold assignments are stored locally in `data/cv_folds_mapped.csv` and are ignored by Git.

## 7. Ethical Considerations and Project Limitations

This project is developed as an educational machine learning prototype.

The dataset represents a limited patient population and may not be representative of all ages, sexes, geographic regions, or clinical settings.

Potential bias, dataset limitations, generalisation, and explainability will be considered during model evaluation.

The project is not intended for clinical diagnosis or medical decision-making.