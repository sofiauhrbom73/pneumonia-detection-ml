# Dataset

This directory stores the local Chest X-Ray Images (Pneumonia) dataset and its manifest for an educational Python and AI assignment, not medical research.

## Source and attribution

The [Kaggle dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) is provided by Paul Mooney and credits the [original Mendeley dataset, version 2](https://data.mendeley.com/datasets/rscbjbr9sj/2), by Daniel Kermany, Kang Zhang, and Michael Goldbaum. The Kaggle description lists the images under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and cites Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell (2018), [doi:10.1016/j.cell.2018.02.010](https://doi.org/10.1016/j.cell.2018.02.010).

This project creates its own manifest and cross-validation assignments and applies preprocessing during loading; it does not redistribute the images. CC BY 4.0 requires appropriate credit, a license link, and an indication of changes when sharing licensed material. Other rights, including privacy rights, may also apply.

The [Mendeley version 3 description](https://data.mendeley.com/datasets/rscbjbr9sj/3), referenced by the separate external identifier mapping, describes its image repository as research-only. The Kaggle page points to version 2, so do not assume the statements apply identically to every copy or version. Check applicable source terms, privacy, and permissions before redistributing images or publishing a demo.

## Dataset layout

The dataset must be placed under `data/chest_xray/` with this structure:

```text
data/chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

## Cleaning and validation

`data/splits.csv` is loaded and cleaned by `src/data_loader.py`. The loader uses pandas to:

- verify that required columns exist;
- remove surrounding whitespace;
- remove rows with missing values;
- normalize labels to `NORMAL` or `PNEUMONIA`;
- normalize validation split names to `val`;
- remove duplicate image paths;
- remove manifest rows for image files that are missing locally;
- reset the final row index.

The original manifest contains no missing values or duplicate image paths. Its split name `validation` is normalized to `val` for consistent use in the project.

The chest X-ray image files and trained model weights are not committed to GitHub.

## Data visualization

`src/visualize_data.py` creates `figures/class_distribution.png`. The figure answers whether the NORMAL and PNEUMONIA classes are balanced within each dataset split.