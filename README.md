# Pneumonia Detection – Machine Learning

## Project Overview

This project aims to develop and evaluate Machine Learning models for detecting signs of pneumonia in chest X-ray images.

The goal is to investigate how Deep Learning and Computer Vision can be used to support medical professionals by identifying image patterns associated with pneumonia.

The project focuses on comparing different pre-trained models, evaluating their performance, and exploring how AI predictions can be explained and interpreted.

**Project type:** Machine Learning / Deep Learning / Computer Vision  
**Programming language:** Python  
**Framework:** PyTorch  
**Project goal:** Grade VG

> This is an educational project and research prototype. It is not intended for clinical diagnosis or medical decision-making.

## Objectives

The main objectives are to:

- Explore and prepare a medical chest X-ray dataset.
- Develop and fine-tune at least two Machine Learning models.
- Compare different model architectures and their performance.
- Evaluate predictions using appropriate classification metrics.
- Investigate model interpretability using Explainable AI.
- Build a separate prediction program that can load a trained model and classify new images.
- Document the methodology, results, limitations, and potential sources of bias.

## Dataset

**Chest X-Ray Images (Pneumonia)**

Source: [Kaggle – Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

The dataset contains chest X-ray images divided into two categories:

- **NORMAL** – Images without pneumonia according to the dataset labels.
- **PNEUMONIA** – Images labelled as showing pneumonia.

The dataset contains approximately 5,863 images.

The images originate from pediatric patients. This is an important limitation when evaluating the potential generalizability of the models.

### Data preparation

The data preparation process will include:

- Exploring the dataset and class distribution.
- Inspecting image quality and dimensions.
- Resizing images.
- Normalizing pixel values.
- Applying suitable data augmentation to training images.
- Preparing training, validation, and test datasets.
- Checking for possible data leakage.

## Machine Learning Models

The project will compare two pre-trained Deep Learning architectures.

### 1. DenseNet121 – Convolutional Neural Network

DenseNet121 is a CNN architecture that uses dense connections between layers.

The model will be initialized with pre-trained weights and fine-tuned for pneumonia classification.

### 2. Vision Transformer (ViT)

Vision Transformer uses a Transformer architecture to analyze images by dividing them into smaller patches.

A pre-trained ViT model will be fine-tuned on the chest X-ray dataset.

### Model comparison

Both models will be trained and evaluated using the same data split and evaluation criteria.

The comparison will investigate:

- Classification performance.
- Generalization to unseen images.
- Training time and computational requirements.
- Differences between CNN and Transformer architectures.

Pre-trained models and relevant model configurations may be sourced from [Hugging Face](https://huggingface.co/models).

## Explainable AI

An important part of the project is investigating how the models arrive at their predictions.

Grad-CAM (Gradient-weighted Class Activation Mapping) will be explored to visualize image regions that influence the CNN model's predictions.

For Vision Transformer, a suitable attribution or attention visualization method will be investigated.

The purpose is to understand whether the models focus on relevant image regions or potentially learn misleading patterns.

## Model Evaluation

The models will be evaluated using several classification metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification accuracy |
| Precision | Proportion of positive predictions that are correct |
| Recall | Proportion of actual positive cases identified |
| F1-score | Balance between precision and recall |
| ROC-AUC | Ability to distinguish between the two classes |
| Confusion Matrix | Overview of correct and incorrect classifications |

Particular attention will be given to false negatives, since failing to identify images labelled as pneumonia is an important risk to investigate in a medical screening context.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep Learning framework |
| Torchvision | Image models and transformations |
| Hugging Face | Pre-trained models |
| Scikit-learn | Evaluation metrics |
| NumPy | Numerical operations |
| Pandas | Data analysis |
| Matplotlib | Data visualization |
| Pillow / OpenCV | Image processing |
| Grad-CAM | Model interpretability |

## Project Structure

The planned project structure:

```text
pneumonia-detection-ml/
│
├── data/
│   └── README.md
│
├── notebooks/
│   └── data_exploration.ipynb
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── explainability.py
│
├── models/
│   └── README.md
│
├── figures/
│
├── tests/
│
├── README.md
├── requirements.txt
└── .gitignore
```

The structure may be adjusted as the project develops.

Dataset files and large model weights will not be committed to GitHub. Instructions for obtaining the data and model files will be provided separately.

## Expected Deliverables

- [ ] Dataset exploration and documented data analysis.
- [ ] Data preprocessing and preparation.
- [ ] Fine-tuned DenseNet121 model.
- [ ] Fine-tuned Vision Transformer model.
- [ ] Comparison of at least two models.
- [ ] Model evaluation and visualizations.
- [ ] Explainable AI visualizations.
- [ ] Separate prediction program.
- [ ] Input validation and error handling.
- [ ] Installation and execution instructions.
- [ ] Documentation of model limitations, bias, and errors.

## Limitations and Ethical Considerations

Medical AI requires careful evaluation.

This project uses a limited dataset and cannot establish clinical reliability.

Important limitations to investigate include:

- Dataset size and class imbalance.
- Patient population and age distribution.
- Potential data leakage.
- False positives and false negatives.
- Model bias and generalization to other populations.
- Differences between the training dataset and real-world clinical data.

The models are intended for educational experimentation only and must not be used to diagnose patients or guide medical treatment.

## Future Improvements

Possible extensions include:

- Testing additional pre-trained models.
- Exploring larger datasets such as NIH ChestX-ray14 or RSNA Pneumonia Detection.
- Improving explainability and visualization.
- Developing a Streamlit application.
- Exploring Google Cloud Vertex AI for model deployment.

## Project Status

**Status:** Planning / Initial Development

The project will be developed step by step, with emphasis on understanding the Machine Learning workflow, justifying technical decisions, and evaluating model performance.

## Installation

For setup instructions, dependencies, and information about the development environment, see the [Installation Guide](INSTALLATION.md).

## Installation and Development Environment

This project uses a Python virtual environment (`venv`) to keep project dependencies isolated from other Python installations.

### 1. Create a Virtual Environment

Open a Bash terminal in the project's root directory and run:

```bash
python -m venv .venv
```

### 2. Activate the Virtual Environment

If you are using Git Bash on Windows:

```bash
source .venv/Scripts/activate
```

If you are using Bash on Linux or macOS:

```bash
source .venv/bin/activate
```

When the environment is activated, `(.venv)` will appear at the beginning of the terminal prompt.

### 3. Deactivate the Virtual Environment

When you are finished working on the project, you can deactivate the environment by running:

```bash
deactivate
```

### 4. Install Project Dependencies

Once the virtual environment is activated, install the required packages using:

```bash
pip install -r requirements.txt
```

The virtual environment is stored in the `.venv/` directory, which is excluded from Git through `.gitignore`. This means the virtual environment itself will not be uploaded to GitHub.

## Dataset and Attribution

This project uses the Chest X-Ray Images (Pneumonia) dataset.

- **Source:** [Kaggle – Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- **Original publication:** Kermany et al. (2018), *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*.
- **Dataset license:** Creative Commons Attribution 4.0 International (CC BY 4.0).

The dataset is used for educational and research purposes. The original images are not included in this repository.

The dataset is subject to its original license and attribution requirements.

## Dataset Documentation

- [Dataset Analysis](DATASET_ANALYSIS.md) – Initial dataset exploration, image counts, duplicate verification, and observations.
- [Dataset Research](DATASET_RESEARCH.md) – Comparison of alternative chest X-ray datasets and dataset selection criteria.
- [Model Research](MODEL_RESEARCH.md) – Comparison of two different deep learning architectures for classifying chest X-ray images as NORMAL or PNEUMONIA.

---

*This project is part of a Python and Machine Learning course.*
