
import argparse
import csv
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import imagehash
from PIL import Image

from scripts.preprocessing.common import IMAGE_EXTENSIONS


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"

PREPROCESSING_REPORT_ROOT = (
    PROJECT_ROOT / "results" / "preprocessing"
)

REPORT_ROOT = (
    PROJECT_ROOT / "results" / "validation"
)

DATASETS = ("dataset1", "dataset2", "dataset3")
SPLITS = ("train", "valid", "test")

HASH_SIZE = 8
HASH_BITS = HASH_SIZE * HASH_SIZE
HIGHFREQ_FACTOR = 4
DEFAULT_THRESHOLD = 8

EXIF_ORIENTATION_TAG = 274

EXIF_TRANSFORMATIONS = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}

HASH_REPORT_PATH = (
    REPORT_ROOT / "perceptual_hashes.csv"
)

PAIR_REPORT_PATH = (
    REPORT_ROOT / "near_duplicate_pairs.csv"
)

SUMMARY_PATH = (
    REPORT_ROOT / "near_duplicate_summary.json"
)

HASH_FIELDS = [
    "dataset",
    "split",
    "filename",
    "image_path",
    "label_path",
    "width",
    "height",
    "sha256",
    "phash",
]

PAIR_FIELDS = [
    "pair_id",
    "dataset_a",
    "split_a",
    "image_a",
    "label_a",
    "phash_a",
    "dataset_b",
    "split_b",
    "image_b",
    "label_b",
    "phash_b",
    "hamming_distance",
    "hash_similarity_percent",
    "similarity_category",
    "relationship",
    "exact_file_match",
    "review_status",
]


def relative_path(path):
    """Return a repository-relative POSIX path."""

    return path.relative_to(
        PROJECT_ROOT
    ).as_posix()


def calculate_sha256(path):
    """Calculate the exact file hash."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_preprocessing_report(dataset_name):
    """Load expected preprocessing statistics."""

    report_path = (
        PREPROCESSING_REPORT_ROOT
        / f"{dataset_name}_summary.json"
    )

    if not report_path.is_file():
        raise FileNotFoundError(
            f"Missing preprocessing report: "
            f"{report_path}"
        )

    with report_path.open(
        "r", encoding="utf-8"
    ) as file:
        report = json.load(file)

    if report.get("dataset") != dataset_name:
        raise ValueError(
            f"Dataset name mismatch: {report_path}"
        )

    return report


def collect_images(directory):
    """Collect images and validate filename stems."""

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Missing directory: {directory}"
        )

    images = []
    seen_stems = set()

    for path in sorted(directory.iterdir()):

        if not path.is_file():
            continue

        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        if path.stem in seen_stems:
            raise ValueError(
                f"Duplicate filename stem: {path}"
            )

        seen_stems.add(path.stem)
        images.append(path)

    if not images:
        raise ValueError(
            f"No images found: {directory}"
        )

    return images


def normalize_image_orientation(source):
    """
    Apply the EXIF orientation directly to image pixels.

    This avoids serializing EXIF metadata, which can fail
    for images containing malformed TIFF rational values.

    The original image file is never modified.
    """

    exif = source.getexif()

    orientation = exif.get(
        EXIF_ORIENTATION_TAG,
        1,
    )

    if (
        type(orientation) is not int
        or orientation not in range(1, 9)
    ):
        raise ValueError(
            f"Invalid EXIF orientation: {orientation}"
        )

    transformation = EXIF_TRANSFORMATIONS.get(
        orientation
    )

    if transformation is not None:
        image = source.transpose(
            transformation
        )
    else:
        image = source.copy()

    rgb_image = image.convert("RGB")

    return rgb_image, orientation


def calculate_phash(image_path):
    """Calculate a 64-bit perceptual hash."""

    try:
        with Image.open(image_path) as source:

            image, orientation = (
                normalize_image_orientation(source)
            )

            width, height = image.size

            if width <= 0 or height <= 0:
                raise ValueError(
                    f"Invalid image dimensions: "
                    f"{image_path}"
                )

            perceptual_hash = imagehash.phash(
                image,
                hash_size=HASH_SIZE,
                highfreq_factor=HIGHFREQ_FACTOR,
            )

            hash_string = str(perceptual_hash)

    except Exception as error:
        raise ValueError(
            f"Cannot calculate perceptual hash for "
            f"{image_path}: {error}"
        ) from error

    if len(hash_string) != HASH_BITS // 4:
        raise ValueError(
            f"Unexpected perceptual hash length: "
            f"{image_path}"
        )

    return {
        "width": width,
        "height": height,
        "phash": hash_string,
        "phash_int": int(hash_string, 16),
        "exif_orientation": orientation,
    }


def scan_split(
    dataset_name,
    split,
    expected_images,
):
    """Generate perceptual hashes for one split."""

    split_root = (
        PROCESSED_ROOT
        / dataset_name
        / split
    )

    image_directory = split_root / "images"
    label_directory = split_root / "labels"

    images = collect_images(image_directory)

    if len(images) != expected_images:
        raise ValueError(
            f"Image count mismatch for "
            f"{dataset_name}/{split}: "
            f"expected {expected_images}, "
            f"found {len(images)}"
        )

    records = []

    print(
        f"\n  Scanning {split} split "
        f"({len(images)} images)..."
    )

    for index, image_path in enumerate(
        images,
        start=1,
    ):

        label_path = (
            label_directory
            / f"{image_path.stem}.txt"
        )

        if not label_path.is_file():
            raise FileNotFoundError(
                f"Missing label: {label_path}"
            )

        hash_result = calculate_phash(
            image_path
        )

        records.append({
            "dataset": dataset_name,
            "split": split,
            "filename": image_path.name,
            "image_path": relative_path(
                image_path
            ),
            "label_path": relative_path(
                label_path
            ),
            "sha256": calculate_sha256(
                image_path
            ),
            **hash_result,
        })

        if (
            index % 500 == 0
            or index == len(images)
        ):
            print(
                f"    Images hashed: "
                f"{index}/{len(images)}"
            )

    orientation_counts = Counter(
        record["exif_orientation"]
        for record in records
    )

    print(
        "    EXIF orientations:",
        dict(sorted(orientation_counts.items())),
    )

    return records


def scan_dataset(dataset_name):
    """Scan every split of a processed dataset."""

    print("\n" + "=" * 65)
    print(f"SCANNING {dataset_name.upper()}")
    print("=" * 65)

    preprocessing_report = (
        load_preprocessing_report(
            dataset_name
        )
    )

    records = []

    for split in SPLITS:

        expected_images = (
            preprocessing_report["splits"]
            [split]["retained_images"]
        )

        records.extend(
            scan_split(
                dataset_name,
                split,
                expected_images,
            )
        )

    expected_total = (
        preprocessing_report["totals"]
        ["retained_images"]
    )

    if len(records) != expected_total:
        raise ValueError(
            f"Dataset total count mismatch: "
            f"{dataset_name}"
        )

    print(
        f"\nTotal images hashed: "
        f"{len(records)}"
    )

    return records


def classify_similarity(distance):
    """Assign a descriptive hash-distance category."""

    if distance == 0:
        return "identical_perceptual_hash"

    if distance <= 4:
        return "very_high_similarity"

    if distance <= 8:
        return "high_similarity"

    return "moderate_similarity"


def classify_relationship(record_a, record_b):
    """Classify the relationship between two images."""

    same_dataset = (
        record_a["dataset"]
        == record_b["dataset"]
    )

    same_split = (
        record_a["split"]
        == record_b["split"]
    )

    if same_dataset and same_split:
        return "same_split"

    if same_dataset:
        return "cross_split"

    if same_split:
        return "cross_dataset_same_split"

    return "cross_dataset_cross_split"


def save_hashes(records, output_path):
    """Save perceptual hashes for reproducibility."""

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=HASH_FIELDS,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(records)


def compare_hashes(
    records,
    threshold,
    output_path,
):
    """Compare all unordered image pairs."""

    total_images = len(records)

    total_possible_pairs = (
        total_images * (total_images - 1) // 2
    )

    comparisons = 0
    candidate_count = 0
    exact_pairs_skipped = 0

    relationship_counts = Counter()
    similarity_counts = Counter()
    distance_counts = Counter()
    dataset_pair_counts = Counter()

    involved_images = set()

    print("\n" + "=" * 65)
    print("COMPARING PERCEPTUAL HASHES")
    print("=" * 65)

    print(f"Total images         : {total_images}")
    print(f"Possible pairs       : {total_possible_pairs:,}")
    print(f"Hamming threshold    : {threshold}")

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=PAIR_FIELDS,
        )

        writer.writeheader()

        for record_a, record_b in combinations(
            records, 2
        ):

            comparisons += 1

            if comparisons % 5_000_000 == 0:
                progress = (
                    comparisons
                    / total_possible_pairs
                    * 100
                )

                print(
                    f"  Compared: "
                    f"{comparisons:,}/"
                    f"{total_possible_pairs:,} "
                    f"({progress:.2f}%)"
                )

            # Exact duplicates belong to M5.3.
            if (
                record_a["sha256"]
                == record_b["sha256"]
            ):
                exact_pairs_skipped += 1
                continue

            distance = (
                record_a["phash_int"]
                ^ record_b["phash_int"]
            ).bit_count()

            if distance > threshold:
                continue

            candidate_count += 1

            relationship = classify_relationship(
                record_a,
                record_b,
            )

            category = classify_similarity(
                distance
            )

            similarity_percent = round(
                (1 - distance / HASH_BITS)
                * 100,
                2,
            )

            relationship_counts[
                relationship
            ] += 1

            similarity_counts[
                category
            ] += 1

            distance_counts[
                distance
            ] += 1

            dataset_pair = "|".join(
                sorted([
                    record_a["dataset"],
                    record_b["dataset"],
                ])
            )

            dataset_pair_counts[
                dataset_pair
            ] += 1

            involved_images.add(
                record_a["image_path"]
            )

            involved_images.add(
                record_b["image_path"]
            )

            writer.writerow({
                "pair_id": (
                    f"NEAR-{candidate_count:07d}"
                ),
                "dataset_a": record_a["dataset"],
                "split_a": record_a["split"],
                "image_a": record_a["image_path"],
                "label_a": record_a["label_path"],
                "phash_a": record_a["phash"],
                "dataset_b": record_b["dataset"],
                "split_b": record_b["split"],
                "image_b": record_b["image_path"],
                "label_b": record_b["label_path"],
                "phash_b": record_b["phash"],
                "hamming_distance": distance,
                "hash_similarity_percent": (
                    similarity_percent
                ),
                "similarity_category": category,
                "relationship": relationship,
                "exact_file_match": False,
                "review_status": "pending",
            })

    if comparisons != total_possible_pairs:
        raise ValueError(
            "Pair comparison count mismatch."
        )

    if sum(
        relationship_counts.values()
    ) != candidate_count:
        raise ValueError(
            "Candidate relationship accounting mismatch."
        )

    if sum(
        similarity_counts.values()
    ) != candidate_count:
        raise ValueError(
            "Candidate similarity accounting mismatch."
        )

    if sum(
        distance_counts.values()
    ) != candidate_count:
        raise ValueError(
            "Candidate distance accounting mismatch."
        )

    print(
        f"  Compared: {comparisons:,}/"
        f"{total_possible_pairs:,} (100.00%)"
    )

    return {
        "total_possible_pairs": (
            total_possible_pairs
        ),
        "pairs_examined": comparisons,
        "exact_duplicate_pairs_skipped": (
            exact_pairs_skipped
        ),
        "perceptual_pairs_compared": (
            comparisons - exact_pairs_skipped
        ),
        "near_duplicate_candidate_pairs": (
            candidate_count
        ),
        "unique_images_in_candidate_pairs": (
            len(involved_images)
        ),
        "relationship_counts": {
            "same_split": (
                relationship_counts["same_split"]
            ),
            "cross_split": (
                relationship_counts["cross_split"]
            ),
            "cross_dataset_same_split": (
                relationship_counts[
                    "cross_dataset_same_split"
                ]
            ),
            "cross_dataset_cross_split": (
                relationship_counts[
                    "cross_dataset_cross_split"
                ]
            ),
        },
        "similarity_counts": {
            "identical_perceptual_hash": (
                similarity_counts[
                    "identical_perceptual_hash"
                ]
            ),
            "very_high_similarity": (
                similarity_counts[
                    "very_high_similarity"
                ]
            ),
            "high_similarity": (
                similarity_counts[
                    "high_similarity"
                ]
            ),
            "moderate_similarity": (
                similarity_counts[
                    "moderate_similarity"
                ]
            ),
        },
        "distance_distribution": {
            str(distance): distance_counts[distance]
            for distance in range(threshold + 1)
        },
        "dataset_pair_counts": dict(
            sorted(dataset_pair_counts.items())
        ),
    }


def build_summary(
    dataset_names,
    records,
    comparison_result,
    threshold,
    elapsed_seconds,
):
    """Build the near-duplicate detection report."""

    dataset_statistics = {}

    for dataset_name in dataset_names:

        dataset_records = [
            record
            for record in records
            if record["dataset"] == dataset_name
        ]

        split_counts = Counter(
            record["split"]
            for record in dataset_records
        )

        unique_hashes = {
            record["phash"]
            for record in dataset_records
        }

        orientation_counts = Counter(
            record["exif_orientation"]
            for record in dataset_records
        )

        dataset_statistics[dataset_name] = {
            "total_images": len(dataset_records),
            "unique_perceptual_hashes": (
                len(unique_hashes)
            ),
            "splits": {
                split: split_counts[split]
                for split in SPLITS
            },
            "exif_orientation_distribution": {
                str(key): count
                for key, count
                in sorted(
                    orientation_counts.items()
                )
            },
            "orientation_corrected_images": sum(
                record["exif_orientation"] != 1
                for record in dataset_records
            ),
        }

    relationship_counts = comparison_result[
        "relationship_counts"
    ]

    potential_leakage_pairs = (
        relationship_counts["cross_split"]
        + relationship_counts[
            "cross_dataset_same_split"
        ]
        + relationship_counts[
            "cross_dataset_cross_split"
        ]
    )

    candidate_count = comparison_result[
        "near_duplicate_candidate_pairs"
    ]

    return {
        "validation_stage": "M5.4",
        "validation_type": (
            "near_duplicate_detection"
        ),
        "hash_algorithm": "pHash",
        "hash_size": HASH_SIZE,
        "hash_bits": HASH_BITS,
        "highfreq_factor": HIGHFREQ_FACTOR,
        "orientation_policy": (
            "manual_exif_pixel_transformation"
        ),
        "distance_metric": "Hamming distance",
        "hamming_threshold": threshold,
        "requested_datasets": dataset_names,
        "datasets": dataset_statistics,
        "totals": {
            "datasets_scanned": len(dataset_names),
            "total_images": len(records),
            "unique_perceptual_hashes": len({
                record["phash"]
                for record in records
            }),
            "orientation_corrected_images": sum(
                record["exif_orientation"] != 1
                for record in records
            ),
            **comparison_result,
            "potential_leakage_candidate_pairs": (
                potential_leakage_pairs
            ),
        },
        "confirmed_near_duplicates": None,
        "confirmed_leakage_pairs": None,
        "dataset_modified": False,
        "duplicates_removed": 0,
        "scan_status": "COMPLETED",
        "validation_status": (
            "REVIEW_REQUIRED"
            if candidate_count > 0
            else "PASSED"
        ),
        "manual_review": (
            "PENDING"
            if candidate_count > 0
            else "NO_CANDIDATES"
        ),
        "leakage_mitigation": "PENDING",
        "elapsed_seconds": round(
            elapsed_seconds, 2
        ),
        "limitations": [
            (
                "Perceptual hash similarity does not "
                "prove that two images are duplicates."
            ),
            (
                "The threshold is a screening "
                "parameter, not a universal standard."
            ),
            (
                "EXIF normalization corrects metadata-based "
                "orientation but is not rotation-invariant."
            ),
            (
                "Cropping, rotation, and major visual "
                "changes may not be detected."
            ),
            (
                "Hash similarity percentage is not "
                "a probability of visual duplication."
            ),
            (
                "No images or annotations are "
                "modified by this script."
            ),
        ],
    }


def print_summary(summary):
    """Print detection statistics."""

    totals = summary["totals"]

    print("\n" + "=" * 65)
    print("NEAR-DUPLICATE DETECTION SUMMARY")
    print("=" * 65)

    for dataset_name, statistics in (
        summary["datasets"].items()
    ):

        print(f"\n{dataset_name.upper()}")

        print(
            f"  Total images       : "
            f"{statistics['total_images']}"
        )

        print(
            f"  Unique pHashes     : "
            f"{statistics['unique_perceptual_hashes']}"
        )

        print(
            f"  EXIF corrected     : "
            f"{statistics['orientation_corrected_images']}"
        )

    print("\n" + "-" * 65)

    print(
        f"Datasets scanned         : "
        f"{totals['datasets_scanned']}"
    )

    print(
        f"Total images             : "
        f"{totals['total_images']}"
    )

    print(
        f"Unique pHashes           : "
        f"{totals['unique_perceptual_hashes']}"
    )

    print(
        f"EXIF corrected images    : "
        f"{totals['orientation_corrected_images']}"
    )

    print(
        f"Possible pairs           : "
        f"{totals['total_possible_pairs']:,}"
    )

    print(
        f"Pairs examined           : "
        f"{totals['pairs_examined']:,}"
    )

    print(
        f"Exact pairs skipped      : "
        f"{totals['exact_duplicate_pairs_skipped']}"
    )

    print(
        f"Candidate pairs          : "
        f"{totals['near_duplicate_candidate_pairs']}"
    )

    print(
        f"Images involved          : "
        f"{totals['unique_images_in_candidate_pairs']}"
    )

    print("\nRELATIONSHIP DISTRIBUTION")

    for relationship, count in (
        totals["relationship_counts"].items()
    ):
        print(f"  {relationship:<30}: {count}")

    print("\nSIMILARITY DISTRIBUTION")

    for category, count in (
        totals["similarity_counts"].items()
    ):
        print(f"  {category:<30}: {count}")

    print("\nHAMMING DISTANCE DISTRIBUTION")

    for distance, count in (
        totals["distance_distribution"].items()
    ):
        print(f"  Distance {distance:<3}: {count}")

    print("\nDATASET PAIR DISTRIBUTION")

    for pair, count in (
        totals["dataset_pair_counts"].items()
    ):
        print(f"  {pair:<25}: {count}")

    print("\n" + "-" * 65)

    print(
        f"Potential leakage pairs  : "
        f"{totals['potential_leakage_candidate_pairs']}"
    )

    print(
        f"Scan status              : "
        f"{summary['scan_status']}"
    )

    print(
        f"Validation status        : "
        f"{summary['validation_status']}"
    )

    print(
        f"Elapsed time             : "
        f"{summary['elapsed_seconds']} seconds"
    )

    print(
        f"\nHash report: "
        f"{relative_path(HASH_REPORT_PATH)}"
    )

    print(
        f"Pair report: "
        f"{relative_path(PAIR_REPORT_PATH)}"
    )

    print(
        f"Summary report: "
        f"{relative_path(SUMMARY_PATH)}"
    )

    print("Dataset modified: False")
    print("Duplicates removed: 0")
    print("=" * 65)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Detect near-duplicate image candidates "
            "using perceptual hashing."
        )
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASETS,
        default=list(DATASETS),
        help="Datasets to scan.",
    )

    parser.add_argument(
        "--threshold",
        type=int,
        default=DEFAULT_THRESHOLD,
        choices=range(13),
        metavar="0-12",
        help="Maximum Hamming distance.",
    )

    args = parser.parse_args()

    dataset_names = list(
        dict.fromkeys(args.datasets)
    )

    start_time = perf_counter()

    print("=" * 65)
    print("M5.4 - NEAR-DUPLICATE DETECTION")
    print("Hash algorithm: pHash (64-bit)")
    print("Orientation policy: Safe manual EXIF")
    print(f"Hamming threshold: {args.threshold}")
    print("=" * 65)

    REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = []

    try:

        for dataset_name in dataset_names:

            records.extend(
                scan_dataset(dataset_name)
            )

        unique_paths = {
            record["image_path"]
            for record in records
        }

        if len(unique_paths) != len(records):
            raise ValueError(
                "Duplicate image paths detected."
            )

        with TemporaryDirectory(
            prefix="near_duplicate_scan_",
            dir=REPORT_ROOT,
        ) as temporary:

            temporary_root = Path(temporary)

            staged_hash_report = (
                temporary_root
                / HASH_REPORT_PATH.name
            )

            staged_pair_report = (
                temporary_root
                / PAIR_REPORT_PATH.name
            )

            staged_summary = (
                temporary_root
                / SUMMARY_PATH.name
            )

            save_hashes(
                records,
                staged_hash_report,
            )

            comparison_result = compare_hashes(
                records,
                args.threshold,
                staged_pair_report,
            )

            elapsed_seconds = (
                perf_counter() - start_time
            )

            summary = build_summary(
                dataset_names=dataset_names,
                records=records,
                comparison_result=comparison_result,
                threshold=args.threshold,
                elapsed_seconds=elapsed_seconds,
            )

            staged_summary.write_text(
                json.dumps(
                    summary,
                    indent=4,
                ) + "\n",
                encoding="utf-8",
            )

            staged_hash_report.replace(
                HASH_REPORT_PATH
            )

            staged_pair_report.replace(
                PAIR_REPORT_PATH
            )

            staged_summary.replace(
                SUMMARY_PATH
            )

        print_summary(summary)

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
    ) as error:

        print(f"\nERROR: {error}")
        print("Scan status: FAILED")

        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
