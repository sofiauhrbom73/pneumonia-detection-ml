# Dataset Analysis

This document records the initial exploration and verification of the Chest X-Ray Images (Pneumonia) dataset used in this project.

## 1. Dataset Information

- **Dataset:** Chest X-Ray Images (Pneumonia)
- **Source:** [Kaggle – Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- **Image classes:** NORMAL and PNEUMONIA
- **Image format:** JPEG
- **Task:** Binary image classification

The dataset is used for an educational assignment to learn Python and AI, not for medical research. The original images are not stored in the GitHub repository.

The Kaggle description lists CC BY 4.0 and credits the original dataset and publication. Source attribution and important version-specific usage caveats are recorded in [data/README.md](../data/README.md#source-and-attribution).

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

## Manifest and Split Audit

The original folder counts above describe 5,856 images, including the 16 images in the original validation folders. The current `data/splits.csv` instead assigns the 5,216 original training images to new training and validation splits and keeps the original 624 test images. The original 16 validation images are not included in this manifest.

### Manifest counts and file existence

On 2026-12-28, the following read-only notebook cell grouped the manifest rows by split and label and checked whether each listed path existed as a file:

```python
from pathlib import Path
import pandas as pd

# Assumes the notebook runs from the notebooks folder.
project_root = Path.cwd().parent
manifest = pd.read_csv(project_root / "data" / "splits.csv")

print(manifest.groupby(["split", "label"]).size())
missing = [
    path for path in manifest["image_path"]
    if not (project_root / path).is_file()
]
print(f"\nManifest rows: {len(manifest)}")
print(f"Missing image files: {len(missing)}")
```

| Manifest split | NORMAL | PNEUMONIA | Total |
|---|---:|---:|---:|
| Train | 1,073 | 3,099 | 4,172 |
| Validation | 268 | 776 | 1,044 |
| Test | 234 | 390 | 624 |
| **Total** | **1,575** | **4,265** | **5,840** |

All 5,840 listed paths existed. This check does not establish that the images are readable, that labels are correct, or that images and patients are unique across splits.

On 2026-12-29, a read-only reconciliation of the six local source folders compared image files directly in each folder with the manifest:

| Source folder | Image files | In manifest | Not in manifest |
|---|---:|---:|---:|
| train/NORMAL | 1,341 | 1,341 | 0 |
| train/PNEUMONIA | 3,875 | 3,875 | 0 |
| val/NORMAL | 8 | 0 | 8 |
| val/PNEUMONIA | 8 | 0 | 8 |
| test/NORMAL | 234 | 234 | 0 |
| test/PNEUMONIA | 390 | 390 | 0 |

All 5,840 manifest paths existed. The only unlisted images in these six folders were the 16 original validation images, intentionally excluded from the manifest. There were no non-image entries directly inside these folders. This check did not inspect the separate nested directory or establish image or patient uniqueness, and it did not modify any files.

### Manifest split overlap

A separate check on 2026-12-28 extracted `person ID + bacteria/virus` keys from PNEUMONIA filenames in the manifest. It found 270 keys shared between train and validation, and no shared keys between train and test or validation and test. These are filename-derived groups, not verified patient identifiers; they indicate a possible leakage risk rather than proof of patient overlap or separation.

### Initial image and duplicate checks

On 2026-12-28, a read-only check of the local manifest found:

- No missing required fields, invalid labels or split names, duplicate paths, missing files, or disagreements between labels and parent folder names.
- All 5,840 listed files were identified as JPEG and decoded with Pillow without reported errors or warnings. This does not establish clinical image quality or correct labels.
- SHA-256 file-content hashes found **9 groups spanning train and validation**, containing 20 manifest entries (10 train and 10 validation). No hash group spanned the manifest test split, and no repeated hash had conflicting labels.

The hash check detects matching file contents, not visually similar files with different bytes. The earlier duplicate verification compared copies of the original directory structure rather than manifest splits. Near-duplicate images and the filename grouping risk still require investigation; the original test set must remain unchanged.

### Repeating the split audit

Run the read-only audit from the repository root:

```bash
python -m src.audit_splits
```

Use `python -m src.audit_splits --details` to list the matched groups and their paths. The audit reads `data/splits.csv` directly and reports invalid rows or missing files rather than using the cleaning loader, which can remove them. It checks matching file-content hashes and PNEUMONIA `person ID + bacteria/virus` filename keys across assigned splits; it also reports how many PNEUMONIA filenames do not match that pattern. It does not write or modify the manifest or images.

On the current local manifest, the audit reports 9 hash groups and 270 filename-key groups spanning train and validation; all 4,265 PNEUMONIA filenames match the key pattern. An exit status of zero means the scan completed, not that the data is leakage-free. Matching filenames do not prove patient identity, NORMAL filenames are not grouped as patients, and near-duplicates and image readability are not checked by this command.

### Near-duplicate screening

On 2026-12-28, a read-only screen compared images assigned to different manifest splits. It corrected image orientation using EXIF metadata where available, converted images to grayscale, and computed a 64-bit horizontal difference fingerprint from a 9-by-8 resized image. The preliminary threshold was at most 2 differing bits. Pairs with matching SHA-256 file-content hashes were excluded because the exact-content audit reports those separately.

| Split pair | Candidate pairs |
|---|---:|
| Test / train | 3,912 |
| Test / validation | 895 |
| Train / validation | 4,628 |
| **Total** | **9,435** |

These are **pairs**, not unique images or confirmed duplicates. Similar chest X-rays can produce similar fingerprints, and the threshold has not been validated against known duplicates. Conversely, transformations such as cropping, rotation, or contrast changes can cause true near-duplicates to be missed. The scan does not identify patients or establish patient-level separation.

To repeat the screen and inspect its five most similar grayscale-thumbnail examples:

```bash
python -m src.audit_near_duplicates
```

Use `--top 20` to show more ranked examples or `--details` to list all candidates in scan order. Each candidate is also assigned a mean absolute difference between 64-by-64 grayscale thumbnails, on a 0-to-255 scale; a lower value prioritizes review but is not a validated duplicate threshold. `--max-distance` can adjust the fingerprint threshold. The command does not write or modify images or the manifest. Review candidates as a data-quality exercise, not for model selection, and keep the original test split unchanged.

### Original provisional cross-validation folds

The original mode, `python -m src.create_cv_folds`, creates three stratified, grouped validation folds from the existing train and validation entries, using seed 42. Groups connect identical file contents and PNEUMONIA filename keys transitively; NORMAL images have no patient grouping beyond identical files. The generator rejects a group crossing the test boundary and keeps the original manifest and test set unchanged. It writes `data/cv_folds.csv`, refuses to overwrite that file, and reports the scikit-learn version. These older folds have known mapped-identifier overlaps; use the mapped option described below instead.

The filename keys are not verified patient IDs, and this grouping does not resolve visually similar files with different hashes. Review of near-duplicate candidates and other Phase 3 checks remains necessary before interpreting model results. The newer DenseNet cross-validation workflow should use the mapped folds described below, not these original folds.

On the current local manifest, using scikit-learn 1.9.1, the generator assigned 5,216 images in 3,783 groups:

| Validation fold | NORMAL | PNEUMONIA | Total |
|---|---:|---:|---:|
| 1 | 447 | 1,292 | 1,739 |
| 2 | 447 | 1,291 | 1,738 |
| 3 | 447 | 1,292 | 1,739 |

These are preliminary fold counts, not model results. The 624 test images are excluded.

### Assessment of an external identifier mapping

On 2026-12-28, a read-only check compared the manifest and provisional folds with the [Kermany Chest X-Ray and OCT patient mapping](https://www.kaggle.com/datasets/rajandasguptaml/kermany-chest-xray-oct-patient-ids-and-splits), version 2, by Rajan Das Gupta (CC BY 4.0). The author reports matching the Kaggle images to Mendeley Data v3 by decoded pixels. The two downloaded metadata files were:

- `cxr_kaggle_patient_map.csv`: SHA-256 `b188cfbc98a5fc09b955d5d0762360eee4cc04583d7b51adb972bf49beea1f69`
- `cxr_mendeley_v3_files.csv`: SHA-256 `e1632a3c644c379f983f36f90409fe4141f42281127291042020a793d9726375`

For each of the 5,840 manifest images, the local decoded grayscale pixels and dimensions matched the corresponding checksum and dimensions in the published Kaggle mapping. The checksum method was MD5 of the grayscale bytes followed by the ASCII text `widthxheight`, as described in the mapping author's `cxr_hash.py`. MD5 was used here for matching records, not as a security guarantee.

Of the manifest images, 5,774 records were marked `exact_pixels` in the published mapping and agreed with the separately published v3 index on identifier, checksum, and dimensions. All 5,216 training/validation images were among those mapped. The remaining 66 were unmatched NORMAL test images. The 16 images in the original validation folder are not in the manifest and were not part of this check.

| Check using the external identifiers | Result |
|---|---:|
| Identifier groups represented in multiple provisional folds | 737 |
| Of these, NORMAL-only / PNEUMONIA-only groups | 183 / 554 |
| Training/validation images in those groups | 2,210 |
| Identifier groups shared by a fold and the matched test images | 0 |

These are **externally derived identifiers**, not patient records verified by this project. The two metadata files come from the same researcher, and this check did not independently compare the original Mendeley image files or verify patient identities. The 66 unmatched test images also prevent a complete identifier-based train/test check. Pixel matches and the external mapping provided evidence that the original folds needed review, not proof of patient-level separation or overlap.

The original fold generator grouped pneumonia filenames by `person` **and** subtype and did not group different NORMAL files by identifier. The external mapping indicates these choices can leave related identifier groups across folds. Do not treat those original folds as patient-disjoint or use them for the final model comparison.

### Mapped identifier folds

The mapped option of `src.create_cv_folds` checks the assessed version 2 mapping's SHA-256 checksum and verifies each manifest image against its mapped grayscale-pixel checksum and dimensions. It creates a separate `data/cv_folds_mapped.csv` from the same 5,216 training/validation images, using three folds and seed 42. Groups connect external identifiers, identical file contents, and identical decoded grayscale pixels transitively. The generator rejects missing training mappings, known groups crossing into test, and conflicting labels for identical images. The 66 unmatched test images remain in the original test set without mapped identifiers.

On the current local data, using scikit-learn 1.9.1, the three validation folds contain 1,739, 1,738, and 1,739 images. The class counts match the earlier table, although 3,391 images received a different fold assignment. A separate check found zero external identifier groups, exact-file groups, or decoded-grayscale checksum groups spanning folds. The held-out test images do not appear in the fold file; no mapped identifier or exact-file group crosses into test. The unmatched test images prevent a complete identifier-based test check. External identifiers remain unverified against patient records.

The fold-aware visual screen found 14,750 candidate pairs across fold/fold and fold/test boundaries; these are not confirmed duplicates. The majority-class baseline was re-run on the mapped folds and again achieved mean balanced accuracy 0.5000 and accuracy 0.7429. Neither result proves the data is leakage-free. The later Phase 3 gate review and educational-use decision are recorded in [WORKFLOW.md](WORKFLOW.md#phase-3-exit-gate-pre-training-validation).

### Screening the unmapped test images

On 2026-12-28, a read-only follow-up grouped the mapped-fold screen's fold/test candidates by the test image's `match` status in the assessed mapping. The screen used the same maximum fingerprint distance of 2 bits and excluded identical file-content hashes. Counts are pairs unless stated otherwise:

| Test images | Images | Candidate pairs with fold images | Test images with at least one candidate |
|---|---:|---:|---:|
| Unmatched | 66 | 475 | 40 |
| Matched | 558 | 4,332 | 327 |

The 475 unmatched-test pairs involve 332 distinct fold images. Of those pairs, 147 link a NORMAL test image to a NORMAL fold image and 328 link a NORMAL test image to a PNEUMONIA fold image. This is not evidence of incorrect labels: the fingerprint can match unrelated images. The 26 unmatched test images without candidates are not cleared of leakage, since the screen can miss near-duplicates. None of these counts establishes a duplicate or patient match, and the original test set was not changed.

### Follow-up correlation screen

On 2026-12-28, a second read-only screen compared each of the 66 unmatched test images with all 5,216 mapped-fold images: 344,256 comparisons, without filtering by the earlier fingerprint. Images were EXIF-transposed, converted to grayscale, and resized to 64 by 64 pixels with Lanczos. Each thumbnail was mean-centered and normalized to unit length; its dot product with another normalized thumbnail is their normalized correlation. No thumbnail had zero variance.

| Correlation threshold | Test images with at least one match at or above threshold | Image pairs at or above threshold |
|---|---:|---:|
| 0.90 | 34 | 883 |
| 0.95 | 0 | 0 |
| 0.98 | 0 | 0 |

The highest correlation was approximately 0.946. Separately, within the 475 earlier fingerprint candidates, 26 pairs reached 0.90 and none reached 0.95. Thresholds summarize similarity, not confirmed duplicates: resizing and correlation can miss transformed images or give similar scores to different images. These results do not identify patients or establish that the 66 test images are independent of training images. The test set, manifest, and folds were not modified.

The thresholds include values reported by [Vangala et al.](https://arxiv.org/abs/2609.37848), a preprint about this benchmark. Their [published audit](https://github.com/bhanuprakashvangala/PediatricCXR-EvaluationChoices) reports 14 of 624 released test images with a best training-image correlation of at least 0.95 and none at 0.98, while a difference hash at radius 5 flagged 582. This is a separate analysis with its own preprocessing and dataset handling, not independent verification of this project's results or proof of patient separation. Its correlation thresholds are not validated patient-identity tests.

The original [Mendeley version 3 description](https://data.mendeley.com/datasets/rscbjbr9sj/3) mentions randomized identifiers and independent patients, but its filename and directory examples also describe OCT images. The description alone does not provide identifiers for the 66 unmatched Kaggle X-rays or independently verify this project's mapping. Reliable identity information for those images remains unavailable in the sources assessed here.

### Decision for the educational assignment

On 2026-12-29, the project owner chose to continue preparing the educational experiment with the provisional mapped folds and to report the remaining limitations. The 66 unmatched test images already have NORMAL class labels; what is missing is a matched identifier, not a class label. The external identifiers are not independently verified patient records, and visual similarity candidates are neither confirmed duplicates nor proof of independence. Possible overlap within cross-validation or between training and test may therefore inflate measured performance.

The original test set, images, manifest, and saved folds remain unchanged by this decision. Do not use test results to select a model, threshold, or hyperparameters. If reliable evidence later confirms overlap, assess a documented exclusion from the training data while preserving the original test set; update the affected folds and baseline before comparing models. This initial decision did not establish clinical validity or by itself complete the pre-training checks; see the later [gate review](WORKFLOW.md#phase-3-exit-gate-pre-training-validation).

### Screening the original provisional folds

The original near-duplicate screen used the manifest's single train/validation split. The following historical command compares the original filename-based folds with one another and with the unchanged test set; see `STARTUP.md` for the mapped-fold command:

```bash
python -m src.audit_near_duplicates --folds --top 20
```

On the local assignments above, using the same preliminary fingerprint threshold of 2 bits, it reported:

| Boundary | Candidate pairs |
|---|---:|
| Fold 1 / fold 2 | 3,281 |
| Fold 1 / fold 3 | 3,222 |
| Fold 2 / fold 3 | 3,400 |
| Fold 1 / test | 1,543 |
| Fold 2 / test | 1,690 |
| Fold 3 / test | 1,574 |
| **Total** | **14,710** |

There were **zero exact-content hash groups crossing these boundaries**. The visual candidates are pairs, not confirmed duplicates or unique images. The screen omits candidates within one fold and can miss transformed near-duplicates. It cannot verify patient separation, so further review and disclosure of residual risk remain necessary.

### Small candidate review of the original folds

On 2026-12-28, an AI-assisted visual review examined one candidate per fold/fold and fold/test boundary. For each boundary, the candidate with the lowest grayscale-thumbnail difference was selected from the screen above; ties were ordered by image paths. This was not an expert review.

| Boundary | First image | Second image | Difference / 255 | Status |
|---|---|---|---:|---|
| Fold 1 / fold 2 | `person344_virus_705.jpeg` | `person652_virus_1234.jpeg` | 13.43 | Uncertain |
| Fold 1 / fold 3 | `person1146_bacteria_3091.jpeg` | `person371_bacteria_1699.jpeg` | 13.87 | Uncertain |
| Fold 1 / test | `person1238_bacteria_3194.jpeg` | `person114_bacteria_546.jpeg` | 13.39 | Uncertain |
| Fold 2 / fold 3 | `person947_bacteria_2872.jpeg` | `person465_bacteria_1980.jpeg` | 12.84 | Uncertain |
| Fold 2 / test | `person584_virus_1128.jpeg` | `person76_virus_138.jpeg` | 15.34 | Uncertain |
| Fold 3 / test | `person1523_bacteria_3980.jpeg` | `person114_bacteria_546.jpeg` | 13.05 | Uncertain |

Differences in framing or visible markers appear in some pairs, but these observations do not establish whether images are transformed duplicates or belong to the same patient. No pair was confirmed as a duplicate or cleared as unrelated. This small, non-random sample consists only of PNEUMONIA-labeled images and repeats one test image; it cannot estimate the rate of true duplicates or rule out leakage elsewhere. The original test set, manifest, and fold assignments were not changed.

## Notebook Cell Guide

The following guide numbers only the code cells in `notebooks/data_exploration.ipynb`, in their current order; each has a Markdown introduction. Numbers may change if cells are added or moved. Most cells assume the notebook's working directory is `notebooks/` and use the original dataset folders, not the manifest assignments. Notebook output can be historical and should be rerun before treating it as a current result.

| Cell | Purpose and important limitations |
|---|---|
| 1. Dataset paths | Defines the dataset paths, classes, and original folder splits; reports whether each dataset copy exists. |
| 2. Compare folder counts | Counts image extensions in each original split and class. If the second copy is missing, reports counts for the first copy only. Requires cell 1. |
| 3. Compare dataset copies | Compares matching filenames and file hashes in the two directory copies. Skips the comparison if the second copy is missing. Requires cells 1 and 2. It is not a cross-split duplicate audit. |
| 4. Original folder counts | Counts images per original split and class. These counts do not represent the current manifest's train/validation assignments. |
| 5. Other files and examples | Lists non-image files under the dataset directory and sample PNEUMONIA filenames. |
| 6. Person-prefix overlap | Extracts filename prefixes such as `person1000` and compares them across the original folder splits. These prefixes are not verified patient identifiers. |
| 7. NORMAL filename examples | Lists examples of NORMAL filenames in each original folder split. |
| 8. Filename patterns | Counts broad filename patterns and displays examples by original split and class. |
| 9. PNEUMONIA filename keys | Compares `person ID + bacteria/virus` filename keys between the original train and test folders only. It does not check the manifest's train/validation split. |
| 10. NORMAL filename keys | Compares complete NORMAL filename stems between the original train and test folders. Matching stems are not verified patient IDs. |
| 11. Proposed train/validation split | Creates an 80/20, class-stratified image-level split from the original training folder in memory, using seed 42. It does not write a file or group related images; the resulting split can have leakage. |
| 12. Manifest counts and existence | Runs the read-only manifest check documented above. It does not create or alter `splits.csv`. |
| 13. Write split manifest | Uses the variables created by cell 11 and the original test folder to create `splits_df`, then **overwrites `data/splits.csv`**. Do not run until the split strategy has been reviewed and the existing manifest is intentionally to be replaced. |
| 14. Check generated paths | Checks whether paths in the in-memory `splits_df` exist; it depends on cell 13 and does not independently reload the saved manifest. Use cell 12 to check the existing manifest without overwriting it. |

Do not use **Run All** while cell 13 can overwrite the manifest. Complete the split audit and document its outcome before replacing split definitions.