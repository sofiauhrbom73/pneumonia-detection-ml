import argparse
import csv
import hashlib
import io
import sys
from bisect import insort
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

try:
    from .audit_splits import read_manifest_rows
except ImportError:
    from audit_splits import read_manifest_rows


@dataclass(frozen=True)
class ImageFingerprint:
    split: str
    label: str
    image_path: str
    content_hash: bytes
    visual_hash: int
    thumbnail: np.ndarray = field(repr=False, compare=False)


def visual_fingerprint(image: Image.Image) -> int:
    image = ImageOps.exif_transpose(image).convert("L")
    pixels = np.asarray(image.resize((9, 8), Image.Resampling.LANCZOS))
    comparisons = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    return int.from_bytes(np.packbits(comparisons).tobytes(), "big")


def load_fingerprints(project_root: str | Path):
    fingerprints = []
    for split, label, image_path, path in read_manifest_rows(project_root):
        try:
            contents = path.read_bytes()
            with Image.open(io.BytesIO(contents)) as image:
                visual_hash = visual_fingerprint(image)
                grayscale = ImageOps.exif_transpose(image).convert("L")
                thumbnail = np.asarray(
                    grayscale.resize((64, 64), Image.Resampling.LANCZOS)
                ).copy()
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            raise ValueError(f"Could not read image {image_path}: {error}") from error

        fingerprints.append(
            ImageFingerprint(
                split=split,
                label=label,
                image_path=image_path,
                content_hash=hashlib.sha256(contents).digest(),
                visual_hash=visual_hash,
                thumbnail=thumbnail,
            )
        )
    return fingerprints


def apply_fold_assignments(fingerprints, folds_path: str | Path):
    if __package__:
        from .create_cv_folds import FOLD_COUNT
    else:
        from create_cv_folds import FOLD_COUNT

    training = {
        image.image_path: image for image in fingerprints if image.split in {"train", "val"}
    }
    assignments = {}
    with Path(folds_path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if (
            reader.fieldnames is None
            or len(reader.fieldnames) != len(set(reader.fieldnames))
            or not {"image_path", "label", "fold"}.issubset(reader.fieldnames)
        ):
            raise ValueError("Fold file must contain image_path, label, and fold columns")
        for line, row in enumerate(reader, start=2):
            if None in row or any(
                not row[key] or not row[key].strip()
                for key in ("image_path", "label", "fold")
            ):
                raise ValueError(f"Missing or extra fields in fold file row {line}")
            path = row["image_path"].strip()
            label = row["label"].strip().upper()
            fold = row["fold"].strip()
            if path in assignments:
                raise ValueError(f"Duplicate image in fold file: {path}")
            if path not in training:
                raise ValueError(f"Fold file contains an image outside train/validation: {path}")
            if label != training[path].label:
                raise ValueError(f"Fold file label does not match manifest: {path}")
            if fold not in {str(number) for number in range(1, FOLD_COUNT + 1)}:
                raise ValueError(f"Invalid fold number in row {line}: {fold}")
            assignments[path] = fold

    missing = training.keys() - assignments.keys()
    if missing:
        raise ValueError(f"Fold file is missing {len(missing)} train/validation images")
    if set(assignments.values()) != {str(number) for number in range(1, FOLD_COUNT + 1)}:
        raise ValueError("Fold file does not contain every expected fold")
    if not any(image.split == "test" for image in fingerprints):
        raise ValueError("Manifest has no test images")

    return [
        replace(image, split=f"fold-{assignments[image.image_path]}")
        if image.split in {"train", "val"}
        else image
        for image in fingerprints
    ]


def compare_splits(fingerprints, max_distance):
    if not 0 <= max_distance <= 64:
        raise ValueError("Maximum distance must be between 0 and 64")

    by_split = defaultdict(list)
    for fingerprint in fingerprints:
        by_split[fingerprint.split].append(fingerprint)
    for split in by_split:
        by_split[split].sort(key=lambda item: item.image_path)

    for left_split, right_split in combinations(sorted(by_split), 2):
        for left in by_split[left_split]:
            for right in by_split[right_split]:
                if left.content_hash == right.content_hash:
                    continue
                distance = (left.visual_hash ^ right.visual_hash).bit_count()
                if distance <= max_distance:
                    yield left, right, distance


def thumbnail_difference(left: ImageFingerprint, right: ImageFingerprint) -> float:
    differences = left.thumbnail.astype(np.int16) - right.thumbnail.astype(np.int16)
    return float(np.abs(differences).mean())


def main():
    parser = argparse.ArgumentParser(
        description="Read-only visual screening for possible near-duplicates across splits."
    )
    parser.add_argument(
        "--max-distance",
        type=int,
        default=2,
        help="Maximum differing bits in a 64-bit visual fingerprint (default: 2).",
    )
    parser.add_argument("--details", action="store_true", help="Print all candidate pairs.")
    parser.add_argument(
        "--folds",
        action="store_true",
        help="Compare provisional cross-validation folds and the test set instead of manifest splits.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=5,
        help="Number of lowest-difference pairs to show without --details (default: 5).",
    )
    arguments = parser.parse_args()
    if not 0 <= arguments.max_distance <= 64:
        parser.error("--max-distance must be between 0 and 64")
    if arguments.top < 0:
        parser.error("--top must be non-negative")
    project_root = Path(__file__).resolve().parents[1]

    try:
        fingerprints = load_fingerprints(project_root)
        if arguments.folds:
            fingerprints = apply_fold_assignments(
                fingerprints, project_root / "data" / "cv_folds.csv"
            )
        split_counts = Counter()
        distance_counts = Counter()
        examples = []
        total = 0
        for left, right, distance in compare_splits(fingerprints, arguments.max_distance):
            total += 1
            split_counts[f"{left.split} + {right.split}"] += 1
            distance_counts[distance] += 1
            difference = thumbnail_difference(left, right)
            line = (
                f"  distance {distance}, grayscale difference {difference:.2f}/255:"
                f" {left.split} [{left.label}] {left.image_path}"
                f" <-> {right.split} [{right.label}] {right.image_path}"
            )
            if arguments.details:
                print(line)
            elif arguments.top:
                insort(examples, (difference, line))
                if len(examples) > arguments.top:
                    examples.pop()
    except (OSError, ValueError, csv.Error) as error:
        print(f"Near-duplicate audit error: {error}", file=sys.stderr)
        return 1

    print(f"Manifest images: {len(fingerprints)}")
    if arguments.folds:
        print("Comparison: provisional validation folds and the unchanged test set")
        hash_splits = defaultdict(set)
        for fingerprint in fingerprints:
            hash_splits[fingerprint.content_hash].add(fingerprint.split)
        exact_groups = sum(len(splits) > 1 for splits in hash_splits.values())
        print(f"Exact-content groups crossing these boundaries: {exact_groups}")
    print(f"Maximum fingerprint distance: {arguments.max_distance}/64")
    print(f"Candidate cross-split pairs with different file-content hashes: {total}")
    for split_pair, count in sorted(split_counts.items()):
        print(f"  {split_pair}: {count} pairs")
    for distance, count in sorted(distance_counts.items()):
        print(f"  distance {distance}: {count} pairs")
    if examples:
        print(
            f"\nShowing {len(examples)} pairs with the lowest grayscale differences; "
            "use --top to show more or --details to list all:"
        )
        print("\n".join(line for _, line in examples))
    print("\nCandidates require review; similar fingerprints do not prove duplicate images or patients.")
    print("Different fingerprints do not rule out near-duplicates. Exact file-hash matches are excluded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
