# Future Work and Improvements

This document lists the remaining work needed to complete the pneumonia detection project.

## 1. Train the DenseNet121 Model

- Run the training script on the training dataset.
- Complete and validate cross-validation for both models on the shared training-data folds, including Colab setup for the real dataset and pretrained weights.
- Compare the models with the implemented majority-class baseline using balanced accuracy and the same folds and metrics.
- Record the training and validation loss for each epoch.
- Save the trained model as `models/densenet121.pth`.
- Consider class weighting or another class-balance strategy if PNEUMONIA recall remains low.

## 2. Evaluate the Model

- After cross-validation selection and retraining, evaluate the selected model and baseline on the separate test dataset.
- Record:
  - Accuracy.
  - Precision.
  - Recall.
  - F1-score.
  - ROC-AUC.
- Save and document the confusion matrix.
- Analyze false positives and false negatives.
- Pay particular attention to PNEUMONIA recall because missed pneumonia cases are important.

## 3. Add Measured Results to the Report

- Update the README with the actual model metrics.
- Add the confusion matrix and relevant result figures.
- Compare performance with a baseline or majority-class predictor.
- Document the selected training hyperparameters and random seed.
- Explain why the chosen metrics are appropriate for the imbalanced dataset.

## 4. Improve the Dataset Workflow

- Verify that there is no patient-level overlap between training, validation, and test sets.
- Investigate duplicate or near-duplicate images.
- Add stronger data-quality checks.
- Examine image dimensions, corrupt files, and unusual image formats.
- Design reproducible, group-aware cross-validation folds where grouping information permits; document uncertainty where it does not.
- Rebuild and validate the dataset split file if the source data changes.

## 5. Investigate Explainable AI

- Add Grad-CAM for DenseNet121.
- Investigate a suitable attention or attribution method for Vision Transformer.
- Save examples of correct and incorrect predictions.
- Compare whether explanations focus on clinically relevant lung regions.
- Document the limitations of heatmaps and attention visualizations.

## 6. Train and Compare Vision Transformer

- Fine-tune a pre-trained Vision Transformer model.
- Use the same preprocessing, dataset splits, hyperparameters, and evaluation process where practical.
- Compare DenseNet121 and Vision Transformer by:
  - Accuracy.
  - Precision.
  - Recall.
  - F1-score.
  - ROC-AUC.
  - Training time.
  - Model size.
  - Inference speed.
- Include the results and comparison in the final report.

## 7. Improve Prediction Input

- Add a command-line or user interface for selecting multiple images.
- Validate file extensions and image dimensions before inference.
- Improve handling of grayscale, RGB, and corrupted images.
- Show a confidence threshold and explicitly mark low-confidence predictions.
- Consider separate confidence calibration for clinical-risk interpretation.

## 8. Improve Testing

- Run the complete pytest suite after every implementation.
- Test model saving and loading.
- Test preprocessing with real chest X-ray images.
- Test a complete training run with a small sample dataset.
- Test evaluation on synthetic predictions with known metrics.
- Add tests for missing models, corrupt checkpoints, and unsupported image formats.
- Add integration tests for the training-to-prediction workflow.

## 9. Investigate Fairness and Bias

- Examine whether the dataset contains useful demographic metadata.
- Investigate performance across available patient subgroups.
- Check for population, hospital, imaging-device, and acquisition-method differences.
- Analyze false positives and false negatives by class or subgroup.
- Document dataset bias and generalization limitations.

## 10. Improve Documentation

- Keep README.md concise and add detailed material here in `documents/`.
- Add measured results and final visualizations.
- Document random seeds and model configurations.
- Record encountered problems and how they were resolved.
- Add a final conclusion and reflection.
- Verify dataset licensing, attribution, and privacy requirements before redistributing images or publishing a demo.
- Add instructions for accessing and preparing the data without committing it to Git.

## 11. Assess Production Readiness

- Add input and output schemas.
- Use a configuration file for paths and hyperparameters.
- Add logging and structured error reporting.
- Review dependency and model security.
- Investigate model monitoring and drift.
- Establish a supported prediction threshold.
- Consider privacy and data-retention requirements.

## 12. Final Presentation

- Prepare a clear summary of the problem and dataset.
- Explain the preprocessing and model choices.
- Present the evaluation results and visualizations.
- Explain the final limitations and ethical scope.
- Demonstrate the prediction script.
- Reflect on what worked, what did not, and what could be improved.
