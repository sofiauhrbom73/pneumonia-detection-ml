# The Reflection

This reflection will describe the pneumonia classification model's actual behavior, limitations, and responsible use. It should be completed after training and evaluation, and updated after testing the second model and external datasets.

The reflection must remain specific to the evidence produced by this project. It should not discuss AI in general or rely on assumptions that have not been tested.

## Where the Model Is Wrong

### Incorrect Predictions

Describe the cases where the model makes the most mistakes.

- What is the false-negative rate for PNEUMONIA?
- What is the false-positive rate for NORMAL?
- Which images are confidently wrong?
- Which types of image, age group, or source are associated with errors?
- Are some errors caused by image quality, cropping, positioning, artifacts, or preprocessing?

Use examples from the test set when discussing important errors. Compare at least:

- Correct PNEUMONIA predictions.
- Incorrect PNEUMONIA predictions.
- Correct NORMAL predictions.
- Incorrect NORMAL predictions.

**Current status:** No trained model or test-result analysis is available yet.

**Evidence to add later:**

- Confusion matrix.
- Recall and precision by class.
- Examples of incorrect predictions.
- Grad-CAM or another explainability result.
- Observations from the second model, if tested.

## Under-Represented Groups and Cases

Describe which patients or cases may be insufficiently represented in the dataset.

- The current public dataset mainly represents pediatric chest X-rays.
- Adult patient data may be missing or under-represented.
- Sex, race, ethnicity, socioeconomic background, and geography may not be documented.
- Different imaging devices and hospitals may be under-represented.
- Bacterial and viral pneumonia may have different visual patterns.
- Normal variations caused by positioning or equipment may be missing.
- Disease severity may not be represented consistently.
- False or uncertain source labels may affect the interpretation of results.

Do not claim that a group is under-represented unless the dataset metadata supports the claim.

**Evidence to add later:**

- Available demographic metadata.
- Image-source and hospital metadata.
- Class distribution.
- Subgroup error analysis.
- Missing metadata and its effect on interpretation.

## Consequences of Real Decisions

Explain what could happen if someone used the model for an actual decision.

- A false negative could delay further examination or clinical attention.
- A false positive could cause unnecessary anxiety, follow-up tests, or treatment pressure.
- An apparently confident result could be mistaken for a clinical diagnosis.
- Different real-world patient groups could experience more errors because of data mismatch.
- The model could be used outside the environment represented by the original dataset.
- Incorrect predictions could affect healthcare decisions if human oversight is absent.

The model should not replace a trained clinician or support clinical treatment decisions.

**Evidence to add later:**

- The chosen error threshold.
- The consequences of false negatives and false positives.
- Confidence calibration.
- External-test performance.
- Human-review requirements.

## What the Model Should Not Be Used For

State limitations clearly.

The model should not be used to:

- Diagnose pneumonia.
- Replace a chest X-ray assessment by a radiologist or clinician.
- Determine treatment, medication, hospitalization, or discharge.
- Prioritize urgent care without human review.
- Support decisions for patients outside the represented population.
- Make decisions using an image of unknown quality or source.
- Combine probabilities directly with clinical recommendations.
- Claim that explainability heatmaps prove a diagnosis or the reason for a prediction.

**Evidence to add later:**

- External validation results.
- Subgroup performance.
- Calibration and confidence analysis.
- Observed failure modes.
- Comparison with the second model.

## What the Model Can Be Used For

Distinguish an educational use case from a clinical use case.

The model can currently support:

- Machine learning experimentation.
- Comparison of model architectures.
- Study of data preparation and evaluation.
- Demonstration of pneumonia-image classification.
- Investigation of false positives and false negatives.
- Discussion of bias and responsible AI limitations.

After the final evaluation, replace this section with only the uses supported by the measured results.

## Own Conclusion About AI Today

End the reflection with an own conclusion about AI use in this area.

Do not summarize AI in general. Make a specific conclusion based on the project's evidence, for example:

- A model can learn visible patterns in chest X-ray images, but the patterns do not establish clinical validity.
- High test accuracy alone does not demonstrate that the model works for other populations or hospitals.
- Visual explanations can show areas associated with a prediction, but they cannot prove the medical reason.
- Automated screening may help organize or support review, but it should not replace clinical judgment.
- A second model or external dataset can reveal differences that are not visible in the original test set.

Complete this conclusion only after the model, metrics, error analysis, and external-testing work are finished.

## Final Reflection Structure

The final reflection should include approximately half a page of concrete answers and cover:

1. The exact kinds of inputs where the model is wrong.
2. The under-represented groups or cases.
3. The possible consequences of real decisions.
4. The specific uses the model should not support.
5. The author's own conclusion about AI in pneumonia-image analysis.
