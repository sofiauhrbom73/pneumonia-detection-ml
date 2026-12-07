# Project Workflow

This document describes the development process and working methodology for the Pneumonia Detection – Machine Learning project.

The project is developed incrementally, with each phase completed, tested, documented, and committed to GitHub before moving on to the next phase.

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

## 2. Project Development Phases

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
- Visualize representative images.
- Document observations and limitations.

**Deliverable:** `notebooks/01_data_exploration.ipynb`

### Phase 3 – Data Preparation and Preprocessing

**Objective:** Prepare the dataset for machine learning.

Tasks:
- Inspect and validate image data.
- Apply appropriate image transformations.
- Prepare training, validation, and test datasets.
- Ensure consistent preprocessing across models.
- Check for potential data leakage.
- Document preprocessing decisions.

**Deliverable:** Prepared datasets and documented preprocessing workflow.

### Phase 4 – Model Development

**Objective:** Train and evaluate two different machine learning models.

Planned architectures:
- DenseNet121 – Pre-trained convolutional neural network.
- Vision Transformer (ViT) – Pre-trained transformer-based image model.

Tasks:
- Load pre-trained models.
- Adapt classification layers for the two target classes.
- Fine-tune the models using the training dataset.
- Monitor training and validation performance.
- Save trained model weights.
- Document training configurations and decisions.

**Deliverable:** Two trained and evaluated models.

### Phase 5 – Model Evaluation and Comparison

**Objective:** Compare model performance and understand their strengths and weaknesses.

Tasks:
- Evaluate both models on the test dataset.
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

### Phase 8 – Final Documentation and Reflection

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
git add .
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

The project is developed as an educational machine learning prototype. It is not intended for clinical diagnosis or medical decision-making.