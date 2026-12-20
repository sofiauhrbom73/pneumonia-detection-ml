# Dataset

This directory stores the local Chest X-Ray Images (Pneumonia) dataset and its manifest.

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