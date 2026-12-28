import argparse
import csv
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path

try:
    from .data_loader import REQUIRED_COLUMNS, SPLIT_ALIASES, VALID_LABELS, VALID_SPLITS
except ImportError:
    from data_loader import REQUIRED_COLUMNS, SPLIT_ALIASES, VALID_LABELS, VALID_SPLITS


PNEUMONIA_KEY = re.compile(r"^(person\d+)_(bacteria|virus)_", re.IGNORECASE)


def read_manifest_rows(project_root: str | Path):
    root = Path(project_root).resolve()
    manifest_path = root / "data" / "splits.csv"
    seen_paths = set()
    row_count = 0

    with manifest_path.open(encoding="utf-8-sig", newline="") as manifest:
        reader = csv.DictReader(manifest)
        if reader.fieldnames is None:
            raise ValueError(f"Manifest is empty: {manifest_path}")
        missing_columns = set(REQUIRED_COLUMNS).difference(reader.fieldnames)
        if missing_columns:
            raise ValueError(f"Manifest is missing columns: {', '.join(sorted(missing_columns))}")

        for row_number, row in enumerate(reader, start=2):
            if None in row or any(
                not row[column] or not row[column].strip()
                for column in REQUIRED_COLUMNS
            ):
                raise ValueError(f"Missing or extra fields in manifest row {row_number}")

            image_path = row["image_path"].strip()
            label = row["label"].strip().upper()
            split = row["split"].strip().lower()
            split = SPLIT_ALIASES.get(split, split)
            if label not in VALID_LABELS:
                raise ValueError(f"Invalid label in manifest row {row_number}: {label}")
            if split not in VALID_SPLITS:
                raise ValueError(f"Invalid split in manifest row {row_number}: {split}")

            path = (root / image_path).resolve()
            if not path.is_relative_to(root):
                raise ValueError(
                    f"Image path outside project root in manifest row {row_number}: {image_path}"
                )
            if path in seen_paths:
                raise ValueError(
                    f"Duplicate image path in manifest row {row_number}: {image_path}"
                )
            if not path.is_file():
                raise FileNotFoundError(
                    f"Image file missing in manifest row {row_number}: {image_path}"
                )
            seen_paths.add(path)
            row_count += 1
            yield split, label, image_path, path

    if not row_count:
        raise ValueError("Manifest contains no image rows")


def audit_splits(project_root: str | Path):
    hashes = defaultdict(list)
    filename_keys = defaultdict(list)
    pneumonia_count = 0
    unrecognized_count = 0
    row_count = 0

    for split, label, image_path, path in read_manifest_rows(project_root):
        digest = hashlib.sha256()
        with path.open("rb") as image:
            for block in iter(lambda: image.read(1024 * 1024), b""):
                digest.update(block)
        entry = (split, image_path)
        hashes[digest.hexdigest()].append(entry)

        if label == "PNEUMONIA":
            pneumonia_count += 1
            match = PNEUMONIA_KEY.match(path.name)
            if match:
                key = f"{match.group(1).lower()}_{match.group(2).lower()}"
                filename_keys[key].append(entry)
            else:
                unrecognized_count += 1
        row_count += 1

    def cross_split_groups(groups):
        return {
            key: sorted(entries)
            for key, entries in sorted(groups.items())
            if len({split for split, _ in entries}) > 1
        }

    return (
        row_count,
        pneumonia_count,
        unrecognized_count,
        cross_split_groups(hashes),
        cross_split_groups(filename_keys),
    )


def print_groups(title, groups, details):
    print(f"\n{title}: {len(groups)}")
    combinations = defaultdict(int)
    for entries in groups.values():
        combinations[" + ".join(sorted({split for split, _ in entries}))] += 1
    for combination, count in sorted(combinations.items()):
        print(f"  {combination}: {count} groups")
    if details:
        for key, entries in groups.items():
            print(f"  {key}")
            for split, image_path in entries:
                print(f"    {split}: {image_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Read-only audit of duplicate files and filename groups across manifest splits."
    )
    parser.add_argument("--details", action="store_true", help="List all matching groups and paths.")
    arguments = parser.parse_args()
    project_root = Path(__file__).resolve().parents[1]

    try:
        total, pneumonia, unmatched, duplicates, keys = audit_splits(project_root)
    except (OSError, ValueError, csv.Error) as error:
        print(f"Split audit error: {error}", file=sys.stderr)
        return 1

    print(f"Manifest images: {total}")
    print(f"PNEUMONIA filenames matched by the key pattern: {pneumonia - unmatched}/{pneumonia}")
    print(f"PNEUMONIA filenames not matched: {unmatched}")
    print_groups("Matching file-content hash groups across splits", duplicates, arguments.details)
    print_groups("PNEUMONIA filename-key groups across splits", keys, arguments.details)
    if duplicates or keys:
        print("\nPotential leakage found; review the reported groups before training.")
    else:
        print("\nNo cross-split matches detected by these checks.")
    print("Filename keys are not verified patient IDs; near-duplicates are not checked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
