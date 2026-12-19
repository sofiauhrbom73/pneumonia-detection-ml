# Pneumonia Detection - Machine Learning

An educational deep learning project that explores and compares models for detecting pneumonia in chest X-ray images.

> This project is a research prototype. It is not intended for clinical diagnosis or medical decision-making.

## Documentation

- [Installation](documents/INSTALLATION.md) - Set up Python and project dependencies.
- [Startup](documents/STARTUP.md) - Run the notebook and project scripts.
- [Project workflow](documents/WORKFLOW.md) - Development phases and working process.
- [Dataset analysis](documents/DATASET_ANALYSIS.md) - Dataset counts, splits, duplicates, and observations.
- [Dataset research](documents/DATASET_RESEARCH.md) - Comparison of available chest X-ray datasets.
- [Model research](documents/MODEL_RESEARCH.md) - DenseNet121 and Vision Transformer selection.

## Project Overview

The project investigates whether pre-trained deep learning models can classify chest X-ray images as **NORMAL** or **PNEUMONIA**.

**Problem statement:** The project predicts whether a chest X-ray image shows signs of pneumonia or not, making this a **binary image classification** problem.

**Dataset choice:** The [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset was selected because it provides labelled X-ray images for two relevant classes and is suitable for a first comparison of convolutional and transformer-based image models.

The planned models are:

- DenseNet121, a convolutional neural network.
- Vision Transformer (ViT), a transformer-based image model.

Both models will be fine-tuned and evaluated using the same data splits and classification metrics.

## Dataset

The project uses the [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset.

- Approximately 5,856 images in the current local dataset.
- Two classes: NORMAL and PNEUMONIA.
- Pediatric patient population.
- Images are not committed to this repository.

For the dataset layout and exploration, see [data/README.md](data/README.md) and [Dataset analysis](documents/DATASET_ANALYSIS.md).

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning framework |
| Torchvision | Image models and transforms |
| Hugging Face Transformers | Pre-trained model support |
| Scikit-learn | Classification metrics |
| Pandas and NumPy | Data analysis |
| Matplotlib and Seaborn | Visualization |
| Pillow | Image processing |
| Jupyter | Interactive notebook development |

## Project Structure

```text
pneumonia-detection-ml/
├── data/                  # Dataset and split definitions
├── documents/             # Installation, workflow, and research documentation
├── notebooks/             # Data exploration and experiments
├── src/                   # Data, training, evaluation, and prediction code
├── models/                # Saved models and model documentation
├── figures/               # Generated visualizations
├── tests/                 # Tests
├── requirements.txt       # Python dependencies
└── README.md              # Project overview
```

## Quick Start

1. Follow the [Installation guide](documents/INSTALLATION.md).
2. Download the dataset and place it under `data/chest_xray/`.
3. Open `notebooks/data_exploration.ipynb` with the project virtual environment.
4. Use [Startup](documents/STARTUP.md) for notebook and script commands.

## Evaluation

The models will be compared using accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices. False negatives receive particular attention because a missed pneumonia case is especially important in a screening context.

Explainability will be investigated with Grad-CAM for convolutional models and a suitable attention or attribution method for Vision Transformer.

## Project Status

**Initial Development**

Dataset acquisition, cleaning, visualization, preprocessing, model training code, evaluation code, and a standalone prediction script have been implemented. Measured model performance and explainability results will be recorded after reproducible model training is complete.

## Report

### Problem

The problem is to classify a chest X-ray image as either **NORMAL** or **PNEUMONIA**. This is a binary image classification task in which the input is an image and the output is a class label with a confidence score.

The system is intended as an educational machine learning experiment. It is not a diagnostic medical device and must not be used to replace professional medical evaluation.

### Data

The project uses the Chest X-Ray Images (Pneumonia) dataset. The dataset contains chest X-ray images from a pediatric population and is organized into training, validation, and test sets.

The project split manifest contains 5,840 image records across the following dataset splits:

| Split | NORMAL | PNEUMONIA | Total |
|---|---:|---:|---:|
| Training | 1,073 | 3,099 | 4,172 |
| Validation | 268 | 776 | 1,044 |
| Test | 234 | 390 | 624 |

The class distribution is imbalanced: PNEUMONIA represents most of the available examples. The class distribution visualization is stored in [figures/class_distribution.png](figures/class_distribution.png).

### Data Preparation

The manifest is loaded with pandas through [src/data_loader.py](src/data_loader.py). The cleaning process verifies required columns, removes missing values and duplicate image paths, normalizes labels and split names, and removes manifest entries whose image files are missing locally.

Before model input, images are converted to RGB, resized to 224 x 224 pixels, converted to tensors, and normalized using ImageNet channel statistics. Training images also receive a small random horizontal flip and rotation as basic data augmentation.

Missing datasets are not uploaded to GitHub. Invalid image files, missing manifest entries, invalid labels, and image-loading failures are handled with explicit Python exceptions and clear error messages.

### Model and Training

The first model is DenseNet121, initialized with the repository's baseline configuration and trained with a two-class output layer. The implementation uses:

- Cross-entropy loss.
- Adam optimization.
- Reproducible random seeds.
- Separate training and validation sets.
- The validation loss to select the best saved checkpoint.
- CPU or CUDA execution depending on availability.

The training entry point is [src/train.py](src/train.py). The save location is `models/densenet121.pth`, but model weights are excluded from GitHub.

### Evaluation

The test set will be used only for final evaluation. [src/evaluate.py](src/evaluate.py) calculates accuracy, precision, recall, F1-score, and ROC-AUC. It also produces a confusion matrix and class-level classification report.

The evaluation metrics should be interpreted together because the dataset is imbalanced. Recall for PNEUMONIA is especially important because a false negative could omit a possible pneumonia case. Accuracy alone does not fully describe this risk.

### Prediction

[src/predict.py](src/predict.py) loads a saved DenseNet121 checkpoint and predicts one image. It prints the predicted class, confidence, and probabilities for both classes. Missing files, unreadable images, invalid checkpoints, and incompatible model weights produce clear errors.

Example:

```bash
python src/predict.py --image path/to/image.jpeg --model models/densenet121.pth
```

### Limitations

The current solution has several important limitations:

- No trained model has been measured or documented as clinically valid.
- The dataset represents mainly pediatric patients and may not generalize to adults or other populations.
- Dataset performance may depend on differences in imaging devices, acquisition procedures, and hospital workflows.
- PNEUMONIA combines different causes and may not represent a single clinical diagnosis.
- The labels reflect the source dataset and may contain annotation or sampling errors.
- The training dataset is class-imbalanced.
- The model can make confident predictions on images outside the dataset distribution.
- Explainability has not yet been validated as a reliable explanation of medical decision-making.
- The code has not been evaluated for real-time clinical deployment, monitoring, calibration, or privacy requirements.
- The prediction threshold is based on a basic two-class softmax output rather than a clinically established operating threshold.

### Ethical and Clinical Scope

Chest X-ray interpretation requires clinical context. An automated result should not be used to diagnose pneumonia, prioritize care, replace a radiologist, or determine treatment.

The project can demonstrate a machine learning workflow and compare model behavior, but it cannot establish medical safety or effectiveness.

## Deliverables

- Dataset exploration and data analysis.
- Reproducible preprocessing and dataset splits.
- Fine-tuned DenseNet121 and Vision Transformer models.
- Model comparison and evaluation.
- Explainable AI visualizations.
- A standalone prediction program.
- Installation and execution documentation.
- Limitations, bias, and ethical considerations.

## Limitations

The dataset is limited in size and represents a pediatric patient population. It may not generalize to other ages, populations, imaging devices, or clinical environments.

The project may contain class imbalance, data leakage risks, false positives, false negatives, and sources of dataset bias. These topics must be investigated and documented.
