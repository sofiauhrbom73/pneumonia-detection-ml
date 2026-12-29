# Pneumonia Detection - Machine Learning

An educational deep learning project that explores and compares models for detecting pneumonia in chest X-ray images.

> This project is an educational assignment. It is not intended for medical research, clinical diagnosis, or medical decision-making.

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

The planned comparison uses shared cross-validation folds and classification metrics for both models and a simple baseline, followed by final evaluation on the held-out test set. The baseline and one DenseNet cross-validation experiment have been run. ViT cross-validation is implemented but has not been run on the real dataset; the final comparison remains outstanding.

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

Balanced accuracy is the primary comparison metric. Accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices will also be reported. False negatives receive particular attention because a missed pneumonia case is especially important in a screening context.

Explainability will be investigated with Grad-CAM for convolutional models and a suitable attention or attribution method for Vision Transformer.

## Project Status

**Planning / Initial Development**

Dataset exploration, a provisional baseline, and an initial DenseNet cross-validation experiment are complete. ViT training, final evaluation, explainability, and the prediction program remain in development. See [Model research](documents/MODEL_RESEARCH.md#initial-densenet-cross-validation) for the preliminary results and limitations.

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

The classes are imbalanced, and patient overlap or near-duplicate images across folds or the test boundary cannot be ruled out. In particular, 66 test images lack matched identifiers in the external mapping. These limitations may affect measured performance; see [Dataset analysis](documents/DATASET_ANALYSIS.md). Results may also include false positives, false negatives, and dataset bias.
