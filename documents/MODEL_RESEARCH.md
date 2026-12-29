# Model Research

This document describes the pre-trained machine learning models selected for the Pneumonia Detection – Machine Learning project.

The objective is to compare two different deep learning architectures for classifying chest X-ray images as NORMAL or PNEUMONIA.

## 1. Model Selection

Two pre-trained architectures have been selected:

1. DenseNet121 – Convolutional Neural Network (CNN).
2. Vision Transformer (ViT) – Transformer-based image classification model.

Both models will be adapted and fine-tuned using the selected chest X-ray dataset.

The purpose is to compare different approaches to image classification using the same cross-validation folds and metrics. A simple baseline will be included; the selected approach and baseline will then be evaluated on the held-out test data.

## 2. DenseNet121

**Source:** PyTorch / Torchvision

**Architecture:** Convolutional Neural Network (CNN)

**Pre-trained weights:** `DenseNet121_Weights.DEFAULT`

Official documentation:
https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.densenet121.html

DenseNet121 is a convolutional neural network based on densely connected layers. Each layer receives feature information from preceding layers, allowing features to be reused throughout the network.

The selected pre-trained weights are trained on ImageNet-1K, which contains approximately one million images across 1,000 categories.

### Planned Implementation

- Load the pre-trained DenseNet121 model using Torchvision.
- Replace the final classification layer with a new layer for two classes.
- Fine-tune the model using the chest X-ray training dataset.
- Evaluate the model using the validation and test datasets.
- Investigate Grad-CAM to visualize image regions relevant to predictions.

## 3. Vision Transformer (ViT)

**Source:** Hugging Face

**Architecture:** Vision Transformer (ViT)

**Model:** `google/vit-base-patch16-224`

Model page:
https://huggingface.co/google/vit-base-patch16-224

ViT is a transformer-based image classification architecture.

Instead of processing an image exclusively through convolutional layers, ViT divides an image into smaller patches and processes them as a sequence of visual tokens using transformer encoder layers.

The selected model was:
- Pre-trained on ImageNet-21k, containing approximately 14 million images and 21,843 classes.
- Subsequently fine-tuned on ImageNet-1K, containing approximately one million images and 1,000 classes.

### Planned Implementation

- Load the pre-trained ViT model using Hugging Face Transformers.
- Replace the classification head to support two classes.
- Fine-tune the model using the chest X-ray training dataset.
- Evaluate the model using the same validation and test data as DenseNet121.
- Investigate suitable attention or attribution visualization methods to understand model predictions.

### Preprocessing comparison

The comparison will use the same saved folds and metrics, but model-specific normalization. This choice follows each pretrained model's normalization rather than treating the two input pipelines as identical:

| Model | Input size | Normalization mean | Normalization standard deviation |
|---|---|---|---|
| DenseNet121, current project transforms | 224 × 224 | `[0.485, 0.456, 0.406]` | `[0.229, 0.224, 0.225]` |
| ViT fold loaders | 224 × 224 | `[0.5, 0.5, 0.5]` | `[0.5, 0.5, 0.5]` |

The current DenseNet pipeline converts the images to three-channel grayscale, resizes directly to 224 × 224, and scales pixels to `[0, 1]` before normalization. It uses random horizontal flips and rotations during training only. This differs from the [DenseNet121 ImageNet-1K V1 inference preset](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.densenet121.html), which resizes to 256 and then center-crops to 224. Keep this difference in mind when interpreting the comparison.

The planned ViT normalization and size are specified by the [checkpoint's preprocessing configuration](https://huggingface.co/google/vit-base-patch16-224/blob/3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3/preprocessor_config.json). Locally, `ViTImageProcessor` in Transformers 5.27.0 interprets that size as 224 × 224 and defaults to rescaling pixels by `1/255`; the configuration itself does not specify the rescaling setting. Transformers is not pinned, so verify and record the actual processor behavior and version when implementing ViT. Avoid rescaling pixels twice.

The fold loaders offer ViT preprocessing through `model="vit"`. Like the DenseNet loaders, they convert images to three-channel grayscale, resize directly to 224 × 224, scale to `[0, 1]`, and use random horizontal flips and rotations only for training. ViT normalization is then applied once. Validation preprocessing is deterministic. The loaders use Torchvision transforms, not `ViTImageProcessor`; do not apply that processor's rescaling and normalization again to these tensors.

Local and Colab checks loaded one training and one validation batch from each saved fold with the ViT option. Colab also passed synthetic ViT tests, a pretrained GPU forward pass, and one synthetic training step before the real-data ViT experiment; see [WORKFLOW.md](WORKFLOW.md#phase-4--model-development). Model-specific normalization is a difference between the experiments, so results cannot isolate architecture alone.

## 4. Transfer Learning and Fine-Tuning

Both models use transfer learning.

Transfer learning means starting with a model that has already learned useful visual features from a large image dataset and adapting it to a new task.

The planned process is:

1. Load the pre-trained model and weights.
2. Replace or adapt the classification head for NORMAL and PNEUMONIA.
3. Train the adapted model using the selected chest X-ray dataset.
4. Fine-tune selected model parameters.
5. Evaluate the resulting model on separate data.

The project will investigate whether pre-trained visual features can be effectively transferred to medical image classification.

## 5. Development and Training Environment

### Local Development

Local development will be performed using:

- Python
- PyTorch
- Torchvision
- Hugging Face Transformers
- Visual Studio Code
- Jupyter Notebook

The local development computer uses Intel UHD Graphics 620 and therefore runs PyTorch using CPU support.

Local development will primarily be used for:
- Data exploration and preprocessing.
- Model implementation.
- Small-scale tests.
- Evaluation and visualization.
- Prediction program development.

### Google Colab

Google Colab will be considered for computationally intensive model training.

A GPU runtime can provide additional computational resources for fine-tuning DenseNet121 and ViT.

The planned workflow is:

1. Develop and test the code locally.
2. Transfer the notebook and required project files to Google Colab.
3. Select a GPU runtime when available.
4. Load the dataset and pre-trained model weights.
5. Fine-tune and evaluate the model.
6. Save model weights and training results.
7. Transfer the relevant outputs back to the project.

Google Colab availability and GPU resources depend on the account and current service limits.

## 6. Model Comparison

Both models and a majority-class baseline will be compared on the same cross-validation folds from the training data. Balanced accuracy is the primary selection metric, and per-fold results and their variation will be reported. The original test set will remain untouched until the approach and settings have been selected.

Provisional grouped fold assignments, the baseline, and DenseNet and ViT cross-validation workflows are implemented. One real-data cross-validation experiment has been completed for each model, using pretrained weights and the final epoch for each fold. The original single-split script still initializes with `weights=None`. Final retraining and held-out test evaluation remain outstanding.

### Provisional baseline result

The majority-class baseline chooses the most frequent label from each fold's training portion and predicts that label for every validation image; it does not read image pixels. On the local provisional folds, it predicted PNEUMONIA in all three:

| Metric | Mean across three folds |
|---|---:|
| Balanced accuracy | 0.5000 |
| Accuracy | 0.7429 |
| PNEUMONIA precision | 0.7429 |
| PNEUMONIA recall | 1.0000 |
| NORMAL recall (specificity) | 0.0000 |
| PNEUMONIA F1 | 0.8525 |
| ROC-AUC | 0.5000 |

These are preliminary validation results, not test results. The command reports each fold and the population standard deviation across folds. High pneumonia recall and accuracy here are misleading on their own: the baseline predicts no NORMAL images. Balanced accuracy averages recall for both classes. Near-duplicate and patient-overlap risks remain unresolved.

An external identifier mapping subsequently indicated groups spanning the original provisional folds. The baseline was re-run on separately generated mapped-identifier folds and produced the same rounded metrics above. The identifiers remain externally derived and 66 test images are unmapped; these are not final model-comparison results. See `DATASET_ANALYSIS.md`.

### Initial DenseNet cross-validation

The first DenseNet121 run used the same saved mapped folds and evaluated the final epoch of each fold. It used ImageNet-1K V1 starting weights, five epochs per fold, batch size 16, Adam at learning rate 0.0001, and seed 42. Training ran in Colab on a Tesla T4 at Git revision `368c4c3b821163a6664b77e2a494b4c904890d1a`; the recorded Python, PyTorch, Torchvision, NumPy, and scikit-learn versions are in the local `results.json`.

| Validation fold | Balanced accuracy | PNEUMONIA recall | NORMAL recall |
|---|---:|---:|---:|
| 1 | 0.9875 | 0.9884 | 0.9866 |
| 2 | 0.9894 | 0.9899 | 0.9888 |
| 3 | 0.9738 | 0.9923 | 0.9553 |
| Mean | 0.9835 | 0.9902 | 0.9769 |
| Population standard deviation | 0.0070 | 0.0016 | 0.0153 |

Mean validation accuracy was 0.9868 and mean ROC-AUC was 0.9993. These high scores are preliminary and may be inflated by unresolved image or patient overlap. The external identifiers are not independently verified patient records, 66 test images lack mapped identifiers, and visual screens do not establish independence. No held-out test images were evaluated and no final model was selected or retrained. The three saved checkpoints are fold models, not a final model. See [Dataset analysis](DATASET_ANALYSIS.md) for the limitations.

### Initial ViT cross-validation

The first ViT run used `google/vit-base-patch16-224` at revision `3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3`, with a new two-class head and all parameters trainable. It used the same saved fold and manifest hashes and the same epochs, batch size, optimizer, learning rate, seed, and final-epoch rule as the DenseNet run. It ran on a Colab Tesla T4 at project revision `3b557c6863d36b1c56e8b65c47c4345fcff5d117` with Transformers 5.24.1. The three checkpoints and report were verified against Colab hashes in both Downloads and `models/vit_cv_run_01`.

| Validation fold | Balanced accuracy | PNEUMONIA recall | NORMAL recall |
|---|---:|---:|---:|
| 1 | 0.9474 | 0.8971 | 0.9978 |
| 2 | 0.9846 | 0.9760 | 0.9933 |
| 3 | 0.9399 | 0.9938 | 0.8859 |
| Mean | 0.9573 | 0.9556 | 0.9590 |
| Population standard deviation | 0.0196 | 0.0420 | 0.0517 |

Mean validation accuracy was 0.9565 and mean ROC-AUC was 0.9982. DenseNet's mean balanced accuracy was higher in these initial runs (0.9835 versus 0.9573), but the models use different pretrained weights and normalization, and only one run of each was performed. These results do not establish statistical significance or select a final model. The same unresolved patient and image overlap risks apply; the held-out test set was not evaluated. The saved checkpoints are fold models, not a final retrained model.

The saved reports are also shown as [metric comparisons](../figures/cv_comparison_01/validation_metrics.png), [fold scores](../figures/cv_comparison_01/validation_folds.png), [loss histories](../figures/cv_comparison_01/validation_loss.png), and [balanced-accuracy histories](../figures/cv_comparison_01/validation_history.png). The same results are available as [Mermaid charts](../figures/cv_comparison_01/validation_mermaid.md). The [CSV](../figures/cv_comparison_01/validation_metrics.csv) contains per-fold values, means, and population standard deviations. These diagrams contain validation results only; loss panels have independent vertical scales. See [Startup](STARTUP.md#compare-validation-results) for regenerating them and producing validation confusion matrices and ROC curves.

The following metrics will be considered:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix

Particular attention will be given to false negative predictions, where a pneumonia image is incorrectly classified as NORMAL.

The comparison will also consider:
- Training time.
- Computational requirements.
- Model complexity.
- Explainability.
- Generalization and limitations.

## 7. Explainability

Explainability is an important part of the project because medical image classification requires careful interpretation.

Planned approaches:

- DenseNet121: Grad-CAM.
- ViT: Attention visualization or another suitable attribution method.

These visualizations will be used to investigate which image regions influence model predictions.

They should not be interpreted as proof that a model has learned clinically meaningful features.

## 8. Model Storage

Trained model weights will be stored locally in the `models/` directory.

Large model files will not be committed to GitHub.

The following information will be documented for each trained model:
- Model architecture.
- Pre-trained model source.
- Training configuration.
- Dataset version.
- Evaluation results.
- Saved model location.

## 9. Current Status

DenseNet and ViT cross-validation have each been run once, and their fold checkpoints are stored locally outside Git.

The next steps are:

- Review the initial comparison of both models and the baseline, including fold variation and limitations.
- Select and retrain an approach before evaluating the held-out test set.