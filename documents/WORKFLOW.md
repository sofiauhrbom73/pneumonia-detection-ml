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
- Create reproducible training, validation, and test splits.
- Preserve the original test dataset for final evaluation.
- Apply appropriate image transformations.
- Prepare data loaders for training, validation, and testing.
- Ensure consistent preprocessing across both models.
- Check for potential data leakage.
- Document preprocessing decisions.

The initial dataset split will use:
- 80% training data.
- 20% validation data.
- The original test dataset kept separate and unchanged.

**Deliverables:**
- `data/splits.csv`
- Prepared datasets and documented preprocessing workflow.

#### Phase 3 Exit Gate: Pre-training Validation

Do not begin full model training until these checks are complete and their results are recorded:

- Confirm every manifest row has an allowed label and split, and every listed image path resolves to a readable image.
- Reconcile manifest counts with the files on disk, broken down by split and class. Record missing, corrupt, duplicate, or unexpected images.
- Keep the original test split unchanged. Create the validation split only from the training data, and do not use test results to select models, thresholds, or hyperparameters.
- Check for exact and near-duplicate images across splits.
- Check for group overlap across train, validation, and test. Use verified patient identifiers when available. Filename-derived keys are only a proxy; record their construction and limitations, and do not describe them as proof of patient-level separation.
- If an overlap is found, resolve it by rebuilding the affected split from the training data where possible. If reliable grouping is not possible, document the unresolved risk before interpreting model results.
- Confirm that evaluation preprocessing is identical for both models and that random augmentation is applied only to training images.
- Run the automated tests, then perform a small end-to-end smoke test that verifies training, checkpoint saving/loading, evaluation, and single-image prediction. Do not treat smoke-test metrics as model results.
- Record the data source/version, split method and seed, class counts, preprocessing, model configuration, and any unresolved limitations.
- Reconcile the README and startup instructions with what is implemented and what has actually been run. Distinguish implemented code from completed experiments and measured results.

**Current local check to resolve:** The manifest currently has 5,840 entries with existing image paths. A filename-derived `person ID + bacteria/virus` key check found 270 keys shared between train and validation, and no such shared keys between either split and test. These are filename-based observations, not verified patient identifiers. Treat the train/validation overlap as an unresolved leakage risk until the split is reviewed or rebuilt; preserve the test split during that work.

### Phase 4 – Model Development

**Objective:** Train and evaluate two different deep learning architectures.

Planned architectures:

1. **DenseNet121** – A pre-trained convolutional neural network (CNN) using transfer learning.
2. **Vision Transformer (ViT)** – A pre-trained transformer-based image classification model using transfer learning.

Tasks:
- Load pre-trained models.
- Adapt classification layers for the two target classes.
- Fine-tune the models using the training dataset.
- Monitor training and validation performance.
- Save trained model weights.
- Document training configurations and decisions.

Both models will use the same documented dataset splits to ensure a fair comparison.

The local development environment will be used for data exploration, implementation, and testing. Google Colab may be used for computationally intensive model training, depending on available hardware and resources.

**Deliverable:** Two trained models.

### Phase 5 – Model Evaluation and Comparison

**Objective:** Compare model performance and understand their strengths and weaknesses.

Tasks:
- Evaluate both models on the same test dataset.
- Calculate accuracy, precision, recall, F1-score, and ROC-AUC.
- Generate confusion matrices.
- Examine false positives and false negatives.
- Compare model performance.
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

Both model architectures will use the same documented data splits and evaluation methodology.

To make experiments reproducible, record:
- Dataset split definitions.
- Random seeds.
- Image preprocessing settings.
- Model architectures and pre-trained weight versions.
- Training configurations and hyperparameters.
- Evaluation metrics and results.

Dataset split definitions are stored in `data/splits.csv`.

## 7. Ethical Considerations and Project Limitations

This project is developed as an educational machine learning prototype.

The dataset represents a limited patient population and may not be representative of all ages, sexes, geographic regions, or clinical settings.

Potential bias, dataset limitations, generalisation, and explainability will be considered during model evaluation.

The project is not intended for clinical diagnosis or medical decision-making.