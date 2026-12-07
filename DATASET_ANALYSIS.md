# Dataset Analysis

This document records the initial exploration and verification of the Chest X-Ray Images (Pneumonia) dataset used in this project.

## 1. Dataset Information

- **Dataset:** Chest X-Ray Images (Pneumonia)
- **Source:** [Kaggle – Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- **Image classes:** NORMAL and PNEUMONIA
- **Image format:** JPEG
- **Task:** Binary image classification

The dataset is used for educational and machine learning research purposes. The original images are not stored in the GitHub repository.

## 2. Dataset Directory Structure

The extracted dataset initially contained two directory levels with the same train, test, and validation folders.

The following directories were investigated:

- `data/chest_xray/`
- `data/chest_xray/chest_xray/`

Both directory structures contained the same number of images in each category and dataset split.

## 3. Image Count Analysis

The following image counts were obtained by inspecting the local dataset using Python.

| Dataset Split | NORMAL | PNEUMONIA | Total |
|---|---:|---:|---:|
| Training | 1,341 | 3,875 | 5,216 |
| Testing | 234 | 390 | 624 |
| Validation | 8 | 8 | 16 |
| **Total** | **1,583** | **4,273** | **5,856** |

### Class Distribution

- NORMAL: approximately 27%
- PNEUMONIA: approximately 73%

The dataset is imbalanced, with substantially more pneumonia images than normal images.

This imbalance must be considered when selecting evaluation metrics and interpreting model performance.

## 4. Duplicate Verification

The two directory structures were compared using SHA-256 hashes.

The comparison checked filenames and file contents for each dataset split and class.

Results:

| Dataset Split / Class | Identical Images |
|---|---:|
| train/NORMAL | 1,341 / 1,341 |
| train/PNEUMONIA | 3,875 / 3,875 |
| test/NORMAL | 234 / 234 |
| test/PNEUMONIA | 390 / 390 |
| val/NORMAL | 8 / 8 |
| val/PNEUMONIA | 8 / 8 |
| **Total** | **5,856 / 5,856** |

All compared images were identical.

The two directory structures therefore contain duplicate copies of the same images. Only one copy is needed for further analysis.

No original images have been deleted or modified as part of this verification.

## 5. Initial Observations

The initial exploration identified several issues that should be considered before model training.

### Class Imbalance

The dataset contains significantly more pneumonia images than normal images.

Accuracy alone will not be sufficient for evaluating the models.

The following metrics will be considered:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix

Particular attention will be given to false negative predictions.

### Small Validation Set

The validation set contains only 16 images, with 8 images per class.

This is too small to provide a reliable estimate of model generalization or support stable model selection.

A revised validation strategy will be investigated before model training.

The existing test set must remain separate and must not be used for model selection or hyperparameter tuning.

### Dataset Limitations

The dataset consists of pediatric chest X-ray images collected in a specific clinical setting.

The results may not generalize to adults, other hospitals, imaging equipment, or different patient populations.

The dataset's labels, collection process, and limitations must be considered when interpreting model performance.

## 6. Initial Conclusions

The dataset is suitable for initial experimentation and learning, but its limited size, class imbalance, and very small validation set are important limitations.

Larger chest X-ray datasets will be investigated before finalizing the training data.

The duplicate directory structure can be simplified after the selected source directory has been verified.

## 7. Next Steps

- Investigate alternative datasets with more images.
- Compare dataset size, labels, access conditions, and limitations.
- Select a suitable dataset for the project.
- Finalize the directory structure.
- Continue image exploration and preprocessing.
- Document image dimensions, quality, and other relevant characteristics.

## Dataset Split and Identifier Analysis

### Dataset structure

The dataset is divided into three subsets:

- Training: 5,216 images
- Testing: 624 images
- Validation: 16 images

### Filename patterns

The dataset uses different filename conventions for the two image classes.

**PNEUMONIA images** use filenames such as:

- `person1000_bacteria_2931.jpeg`
- `person1000_virus_1681.jpeg`

**NORMAL images** use filenames such as:

- `IM-0115-0001.jpeg`
- `NORMAL2-IM-1427-0001.jpeg`

### Identifier overlap analysis

Filename-based checks were performed to investigate whether identifiers occur in both the training and test subsets.

For PNEUMONIA images, identifiers were constructed using both the person prefix and the subtype (`bacteria` or `virus`).

| Check | Training keys | Test keys | Overlap |
|---|---:|---:|---:|
| PNEUMONIA | 2,443 | 203 | 0 |

For NORMAL images, the complete filename stem was used as the key.

| Check | Training keys | Test keys | Overlap |
|---|---:|---:|---:|
| NORMAL | 1,341 | 234 | 0 |

An initial comparison using only the `person` prefix in PNEUMONIA filenames found 170 overlapping prefixes. However, these overlaps disappeared when the subtype was included in the key.

### Limitations

These checks found no identical filename-based keys between the training and test subsets.

However, filename-based matching does not prove patient-level separation. The available dataset does not provide verified patient identifiers or metadata that would allow patient-level overlap to be confirmed.

Therefore, the results should be interpreted as filename-based checks rather than proof that all images belong to different patients across the subsets.

The original training, validation and test splits will be preserved during further analysis.