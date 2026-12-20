from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = ["image_path", "label", "split"]
VALID_LABELS = {"NORMAL", "PNEUMONIA"}
VALID_SPLITS = {"train", "val", "test"}
SPLIT_ALIASES = {
    "validate": "val",
    "validation": "val",
}


def load_split_manifest(
    project_root: str | Path,
    verify_images: bool = True,
) -> pd.DataFrame:
    """Load and clean the dataset split manifest."""
    root = Path(project_root).resolve()
    manifest_path = root / "data" / "splits.csv"

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset split manifest not found: {manifest_path}")

    data = pd.read_csv(manifest_path)

    missing_columns = set(REQUIRED_COLUMNS).difference(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Manifest is missing required columns: {missing}")

    data = data.loc[:, REQUIRED_COLUMNS].copy()

    for column in REQUIRED_COLUMNS:
        data[column] = data[column].astype("string").str.strip()

    data = data.dropna(subset=REQUIRED_COLUMNS)
    data["label"] = data["label"].str.upper()
    data["split"] = data["split"].str.lower().replace(SPLIT_ALIASES)

    data = data[
        data["label"].isin(VALID_LABELS)
        & data["split"].isin(VALID_SPLITS)
    ].copy()
    data = data.drop_duplicates(subset=["image_path"], keep="first")

    if verify_images:
        data["absolute_path"] = data["image_path"].apply(
            lambda image_path: root / image_path
        )
        data = data.loc[
            data["absolute_path"].apply(lambda path: path.is_file())
        ].copy()
        data = data.drop(columns=["absolute_path"])

    data = data.reset_index(drop=True)
    return data


def get_split_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Return image counts grouped by split and label."""
    if data.empty:
        return pd.DataFrame(columns=["split", "label", "count"])

    return (
        data.groupby(["split", "label"], observed=True)
        .size()
        .rename("count")
        .reset_index()
        .sort_values(["split", "label"])
        .reset_index(drop=True)
    )


if __name__ == "__main__":
    cleaned_data = load_split_manifest(Path(__file__).resolve().parents[1])
    print(cleaned_data.shape)
    print(get_split_summary(cleaned_data).to_string(index=False))