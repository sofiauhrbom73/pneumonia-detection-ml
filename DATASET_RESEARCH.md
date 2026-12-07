# Dataset Research

This document investigates alternative chest X-ray datasets that may be suitable for the Pneumonia Detection – Machine Learning project.

The objective is to identify a dataset with more images and sufficient label quality for training and evaluating pneumonia classification models.

No alternative dataset has been selected yet.

## 1. Current Dataset

**Chest X-Ray Images (Pneumonia) – Kaggle**

Source: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Initial local analysis:

- 5,856 images detected across the train, test, and validation folders.
- Two classes: NORMAL and PNEUMONIA.
- Pediatric chest X-ray images.
- 16 images in the validation set.
- Approximately 73% of images belong to the PNEUMONIA class.

### Initial Assessment

The dataset is convenient for initial experiments but has limitations in size, class distribution, and validation data.

## 2. Alternative Datasets

### 2.1 NIH ChestX-ray14

- 112,120 frontal chest X-ray images.
- 30,805 patients.
- Fourteen thoracic disease labels, including pneumonia.
- Includes a No Finding label.

**Advantages:**
- Substantially larger than the current dataset.
- Includes pneumonia as a specific finding.
- Provides patient identifiers and metadata.
- Suitable for multi-label classification research.

**Limitations:**
- Labels were extracted from radiology reports using natural language processing.
- Labels may contain errors or uncertainty.
- No Finding must not automatically be interpreted as a clinically normal image.
- Requires additional preprocessing and label handling.

**Source:** https://nihcc.app.box.com/v/ChestXray-NIHCC

**Publication:** Wang et al. (2017), ChestX-ray8: Hospital-Scale Chest X-Ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases.

### 2.2 CheXpert

- 224,316 chest radiographs.
- 65,240 patients.
- Fourteen observations, including pneumonia.
- Includes associated radiology reports.

**Advantages:**
- Large dataset.
- Includes pneumonia and several other thoracic findings.
- Provides uncertainty labels.
- Suitable for more advanced classification experiments.

**Limitations:**
- Uncertain labels require a defined handling strategy.
- Multi-label classification is more complex than binary classification.
- Additional work is required to define suitable training and evaluation labels.

**Source:** https://aimi.stanford.edu/datasets/chexpert-chest-x-rays

**Publication:** CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison.

### 2.3 RSNA Pneumonia Detection Challenge

- Approximately 30,000 chest X-ray images.
- Focused specifically on pneumonia detection.
- Includes radiologist annotations and bounding boxes.

**Advantages:**
- Directly related to the project's classification objective.
- Includes pneumonia-specific annotations.
- Provides opportunities to investigate both classification and localization.

**Limitations:**
- Requires additional preprocessing.
- Images are provided in DICOM format.
- Bounding boxes and image-level labels require careful interpretation.
- Dataset access and usage conditions must be reviewed.

**Source:** https://www.rsna.org/artificial-intelligence/ai-image-challenge/RSNA-Pneumonia-Detection-Challenge-2018

### 2.4 MIMIC-CXR

- 377,110 chest X-ray images.
- 227,835 imaging studies.
- 64,588 patients.
- Includes radiology reports.
- Images are provided in DICOM format.

**Advantages:**
- Very large dataset.
- Rich clinical information.
- Suitable for more advanced medical imaging research.

**Limitations:**
- Requires credentialed access.
- Requires completion of specified training and a signed data use agreement.
- More complex data preparation and label extraction.
- More administrative work than the other alternatives.

**Source:** https://physionet.org/content/mimic-cxr/2.1.0/

## 3. Dataset Comparison

| Dataset | Images | Main focus | Access complexity |
|---|---:|---|---|
| Kaggle Pneumonia | 5,856 locally verified | Binary classification | Low |
| NIH ChestX-ray14 | 112,120 | Multi-label classification | Low |
| CheXpert | 224,316 | Multi-label classification | Moderate |
| RSNA Pneumonia | Approximately 30,000 | Pneumonia detection | Moderate |
| MIMIC-CXR | 377,110 | Multi-label clinical imaging | High |

Image counts refer to published dataset descriptions and may represent images, studies, or other units. They should not be assumed to be directly comparable without further investigation.

## 4. Dataset Selection Criteria

The final dataset should be evaluated using the following criteria:

- Number of images and unique patients.
- Availability and quality of pneumonia labels.
- Availability of normal or no-finding images.
- Training, validation, and test split quality.
- Patient-level separation to prevent data leakage.
- Image format and preprocessing requirements.
- Access conditions and licensing.
- Suitability for comparing DenseNet121 and Vision Transformer models.
- Computational requirements for local or cloud-based training.

## 5. Initial Assessment

The most relevant alternatives for this project are:

**RSNA Pneumonia Detection Challenge**

This dataset is closely aligned with the project's pneumonia detection objective and includes radiologist annotations.

**NIH ChestX-ray14**

This dataset provides a substantially larger collection of chest X-ray images and includes a pneumonia label. However, its multi-label structure and automatically extracted labels require additional consideration.

**CheXpert**

This dataset offers a large number of images and is interesting for more advanced experiments, but uncertain labels increase the complexity of the project.

**MIMIC-CXR**

This is a valuable research resource but requires more administrative and technical effort than may be appropriate for the initial course project.

## 6. Current Status

No alternative dataset has been selected or downloaded yet.

The next step is to investigate the RSNA and NIH datasets in more detail and determine which provides the best balance between:

- Dataset size.
- Label quality.
- Accessibility.
- Data preparation complexity.
- Suitability for the course requirements.

The final dataset selection and its rationale will be documented before model training begins.