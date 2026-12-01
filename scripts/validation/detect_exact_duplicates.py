
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from scripts.preprocessing.common import IMAGE_EXTENSIONS


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_ROOT = (
    PROJECT_ROOT / "data" / "processed"
)

PREPROCESSING_REPORT_ROOT = (
    PROJECT_ROOT / "results" / "preprocessing"
)

VALIDATION_REPORT_ROOT = (
    PROJECT_ROOT / "results" / "validation"
)

DATASETS = (
    "dataset1",
    "dataset2",
    "dataset3",
)

SPLITS = (
    "train",
    "valid",
    "test",
)

HASH_CHUNK_SIZE = 1024 * 1024

SUMMARY_PATH = (
    VALIDATION_REPORT_ROOT
    / "exact_duplicate_summary.json"
)

DUPLICATE_REPORT_PATH = (
    VALIDATION_REPORT_ROOT
    / "exact_duplicate_groups.csv"
)

CSV_FIELDS = [
    "group_id",
    "sha256",
    "group_size",
    "dataset",
    "split",
    "filename",
    "image_path",
    "label_path",
    "file_size_bytes",
    "same_split_duplicate",
    "cross_split_duplicate",
    "cross_dataset_duplicate",
    "cross_dataset_cross_split_duplicate",
]


def relative_path(path):
    """Return a repository-relative POSIX path."""

    return path.relative_to(
        PROJECT_ROOT
    ).as_posix()


def calculate_sha256(file_path):
    """Calculate SHA-256 using chunked file reading."""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:

        while True:

            chunk = file.read(
                HASH_CHUNK_SIZE
            )

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


def load_preprocessing_report(dataset_name):
    """Load the preprocessing report."""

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
        "r",
        encoding="utf-8",
    ) as file:

        report = json.load(file)

    if report.get("dataset") != dataset_name:
        raise ValueError(
            f"Dataset name mismatch: {report_path}"
        )

    return report


def collect_images(image_directory):
    """Collect images from a processed split."""

    if not image_directory.is_dir():
        raise FileNotFoundError(
            f"Missing image directory: "
            f"{image_directory}"
        )

    images = []
    seen_stems = set()

    for path in sorted(
        image_directory.iterdir()
    ):

        if not path.is_file():
            continue

        if (
            path.suffix.lower()
            not in IMAGE_EXTENSIONS
        ):
            continue

        if path.stem in seen_stems:
            raise ValueError(
                f"Duplicate filename stem: {path}"
            )

        seen_stems.add(path.stem)

        images.append(path)

    if not images:
        raise ValueError(
            f"No images found: {image_directory}"
        )

    return images


def scan_split(
    dataset_name,
    split,
    expected_images,
):
    """Calculate hashes for every image in a split."""

    split_root = (
        PROCESSED_ROOT
        / dataset_name
        / split
    )

    image_directory = (
        split_root / "images"
    )

    label_directory = (
        split_root / "labels"
    )

    images = collect_images(
        image_directory
    )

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

        file_size = (
            image_path.stat().st_size
        )

        if file_size <= 0:
            raise ValueError(
                f"Empty image: {image_path}"
            )

        sha256 = calculate_sha256(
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
            "file_size_bytes": file_size,
            "sha256": sha256,
        })

        if (
            index % 500 == 0
            or index == len(images)
        ):

            print(
                f"    Images hashed: "
                f"{index}/{len(images)}"
            )

    return records


def scan_dataset(dataset_name):
    """Scan all processed splits of a dataset."""

    print("\n" + "=" * 65)

    print(
        f"SCANNING {dataset_name.upper()}"
    )

    print("=" * 65)

    preprocessing_report = (
        load_preprocessing_report(
            dataset_name
        )
    )

    records = []
    split_counts = {}

    for split in SPLITS:

        expected_images = (
            preprocessing_report["splits"]
            [split]["retained_images"]
        )

        split_records = scan_split(
            dataset_name=dataset_name,
            split=split,
            expected_images=expected_images,
        )

        records.extend(split_records)

        split_counts[split] = len(
            split_records
        )

    expected_total = (
        preprocessing_report["totals"]
        ["retained_images"]
    )

    if len(records) != expected_total:
        raise ValueError(
            f"Total image count mismatch: "
            f"{dataset_name}"
        )

    print(
        f"\nTotal images hashed: "
        f"{len(records)}"
    )

    return records, split_counts


def classify_duplicate_group(records):
    """Classify duplicate relationships."""

    dataset_splits = defaultdict(set)
    dataset_split_counts = defaultdict(int)

    datasets = set()
    splits = set()

    for record in records:

        dataset = record["dataset"]
        split = record["split"]

        datasets.add(dataset)
        splits.add(split)

        dataset_splits[dataset].add(
            split
        )

        dataset_split_counts[
            (dataset, split)
        ] += 1

    same_split_duplicate = any(
        count > 1
        for count
        in dataset_split_counts.values()
    )

    cross_split_duplicate = any(
        len(split_names) > 1
        for split_names
        in dataset_splits.values()
    )

    cross_dataset_duplicate = (
        len(datasets) > 1
    )

    cross_dataset_cross_split_duplicate = (
        len(datasets) > 1
        and len(splits) > 1
    )

    return {
        "same_split_duplicate": (
            same_split_duplicate
        ),
        "cross_split_duplicate": (
            cross_split_duplicate
        ),
        "cross_dataset_duplicate": (
            cross_dataset_duplicate
        ),
        "cross_dataset_cross_split_duplicate": (
            cross_dataset_cross_split_duplicate
        ),
    }


def find_duplicate_groups(records):
    """Group images with identical SHA-256 hashes."""

    hash_index = defaultdict(list)

    for record in records:

        hash_index[
            record["sha256"]
        ].append(record)

    duplicate_groups = []

    for sha256, members in sorted(
        hash_index.items()
    ):

        if len(members) < 2:
            continue

        members = sorted(
            members,
            key=lambda record: (
                record["dataset"],
                SPLITS.index(
                    record["split"]
                ),
                record["image_path"],
            ),
        )

        classification = (
            classify_duplicate_group(
                members
            )
        )

        group_id = (
            f"EXACT-"
            f"{len(duplicate_groups) + 1:05d}"
        )

        duplicate_groups.append({
            "group_id": group_id,
            "sha256": sha256,
            "group_size": len(members),
            **classification,
            "members": members,
        })

    return hash_index, duplicate_groups


def build_dataset_statistics(
    dataset_name,
    records,
    duplicate_groups,
    split_counts,
):
    """Build duplicate statistics per dataset."""

    dataset_records = [
        record
        for record in records
        if record["dataset"] == dataset_name
    ]

    dataset_hashes = {
        record["sha256"]
        for record in dataset_records
    }

    involved_groups = [
        group
        for group in duplicate_groups
        if any(
            member["dataset"] == dataset_name
            for member in group["members"]
        )
    ]

    duplicate_images = sum(
        1
        for group in involved_groups
        for member in group["members"]
        if member["dataset"] == dataset_name
    )

    same_split_groups = 0
    cross_split_groups = 0
    cross_dataset_groups = 0

    for group in involved_groups:

        local_members = [
            member
            for member in group["members"]
            if member["dataset"] == dataset_name
        ]

        classification = (
            classify_duplicate_group(
                local_members
            )
        )

        if classification[
            "same_split_duplicate"
        ]:
            same_split_groups += 1

        if classification[
            "cross_split_duplicate"
        ]:
            cross_split_groups += 1

        if group[
            "cross_dataset_duplicate"
        ]:
            cross_dataset_groups += 1

    return {
        "total_images": len(dataset_records),
        "unique_sha256_hashes": len(
            dataset_hashes
        ),
        "duplicate_groups_involved": len(
            involved_groups
        ),
        "images_in_duplicate_groups": (
            duplicate_images
        ),
        "redundant_images_within_dataset": (
            len(dataset_records)
            - len(dataset_hashes)
        ),
        "same_split_duplicate_groups": (
            same_split_groups
        ),
        "cross_split_duplicate_groups": (
            cross_split_groups
        ),
        "cross_dataset_duplicate_groups": (
            cross_dataset_groups
        ),
        "splits": split_counts,
    }


def build_summary(
    dataset_names,
    records,
    hash_index,
    duplicate_groups,
    split_counts,
):
    """Build the complete duplicate detection summary."""

    total_images = len(records)

    unique_hashes = len(hash_index)

    duplicate_images = sum(
        group["group_size"]
        for group in duplicate_groups
    )

    redundant_images = sum(
        group["group_size"] - 1
        for group in duplicate_groups
    )

    same_split_groups = sum(
        group["same_split_duplicate"]
        for group in duplicate_groups
    )

    cross_split_groups = sum(
        group["cross_split_duplicate"]
        for group in duplicate_groups
    )

    cross_dataset_groups = sum(
        group["cross_dataset_duplicate"]
        for group in duplicate_groups
    )

    cross_dataset_cross_split_groups = sum(
        group[
            "cross_dataset_cross_split_duplicate"
        ]
        for group in duplicate_groups
    )

    if total_images != (
        unique_hashes + redundant_images
    ):
        raise ValueError(
            "Duplicate accounting mismatch."
        )

    dataset_statistics = {
        dataset_name: build_dataset_statistics(
            dataset_name=dataset_name,
            records=records,
            duplicate_groups=duplicate_groups,
            split_counts=split_counts[
                dataset_name
            ],
        )
        for dataset_name in dataset_names
    }

    return {
        "validation_stage": "M5.3",
        "validation_type": (
            "exact_duplicate_detection"
        ),
        "hash_algorithm": "SHA-256",
        "requested_datasets": dataset_names,
        "datasets": dataset_statistics,
        "totals": {
            "datasets_scanned": len(
                dataset_names
            ),
            "total_images": total_images,
            "unique_sha256_hashes": (
                unique_hashes
            ),
            "duplicate_hash_groups": len(
                duplicate_groups
            ),
            "images_in_duplicate_groups": (
                duplicate_images
            ),
            "redundant_images": (
                redundant_images
            ),
            "same_split_duplicate_groups": (
                same_split_groups
            ),
            "cross_split_duplicate_groups": (
                cross_split_groups
            ),
            "cross_dataset_duplicate_groups": (
                cross_dataset_groups
            ),
            "cross_dataset_cross_split_groups": (
                cross_dataset_cross_split_groups
            ),
            "redundant_image_rate": round(
                redundant_images
                / total_images
                * 100,
                4,
            ),
        },
        "duplicate_groups": duplicate_groups,
        "dataset_modified": False,
        "duplicates_removed": 0,
        "scan_status": "COMPLETED",
        "validation_status": (
            "REVIEW_REQUIRED"
            if duplicate_groups
            else "PASSED"
        ),
        "near_duplicate_detection": "PENDING",
        "leakage_mitigation": "PENDING",
    }


def save_reports(summary, duplicate_groups):
    """Save JSON and CSV duplicate reports."""

    VALIDATION_REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    SUMMARY_PATH.write_text(
        json.dumps(
            summary,
            indent=4,
        ) + "\n",
        encoding="utf-8",
    )

    with DUPLICATE_REPORT_PATH.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CSV_FIELDS,
        )

        writer.writeheader()

        for group in duplicate_groups:

            for member in group["members"]:

                writer.writerow({
                    "group_id": group["group_id"],
                    "sha256": group["sha256"],
                    "group_size": group["group_size"],
                    "dataset": member["dataset"],
                    "split": member["split"],
                    "filename": member["filename"],
                    "image_path": member["image_path"],
                    "label_path": member["label_path"],
                    "file_size_bytes": (
                        member["file_size_bytes"]
                    ),
                    "same_split_duplicate": (
                        group["same_split_duplicate"]
                    ),
                    "cross_split_duplicate": (
                        group["cross_split_duplicate"]
                    ),
                    "cross_dataset_duplicate": (
                        group["cross_dataset_duplicate"]
                    ),
                    "cross_dataset_cross_split_duplicate": (
                        group[
                            "cross_dataset_cross_split_duplicate"
                        ]
                    ),
                })


def print_summary(summary):
    """Print the exact duplicate detection results."""

    totals = summary["totals"]

    print("\n" + "=" * 65)
    print("EXACT DUPLICATE DETECTION SUMMARY")
    print("=" * 65)

    for dataset_name, statistics in (
        summary["datasets"].items()
    ):

        print(
            f"\n{dataset_name.upper()}"
        )

        print(
            f"  Total images           : "
            f"{statistics['total_images']}"
        )

        print(
            f"  Unique hashes          : "
            f"{statistics['unique_sha256_hashes']}"
        )

        print(
            f"  Duplicate groups       : "
            f"{statistics['duplicate_groups_involved']}"
        )

        print(
            f"  Same-split groups      : "
            f"{statistics['same_split_duplicate_groups']}"
        )

        print(
            f"  Cross-split groups     : "
            f"{statistics['cross_split_duplicate_groups']}"
        )

        print(
            f"  Cross-dataset groups   : "
            f"{statistics['cross_dataset_duplicate_groups']}"
        )

    print("\n" + "-" * 65)

    print(
        f"Datasets scanned             : "
        f"{totals['datasets_scanned']}"
    )

    print(
        f"Total images                 : "
        f"{totals['total_images']}"
    )

    print(
        f"Unique SHA-256 hashes        : "
        f"{totals['unique_sha256_hashes']}"
    )

    print(
        f"Duplicate hash groups        : "
        f"{totals['duplicate_hash_groups']}"
    )

    print(
        f"Images in duplicate groups   : "
        f"{totals['images_in_duplicate_groups']}"
    )

    print(
        f"Redundant images             : "
        f"{totals['redundant_images']}"
    )

    print(
        f"Same-split groups            : "
        f"{totals['same_split_duplicate_groups']}"
    )

    print(
        f"Cross-split groups           : "
        f"{totals['cross_split_duplicate_groups']}"
    )

    print(
        f"Cross-dataset groups         : "
        f"{totals['cross_dataset_duplicate_groups']}"
    )

    print(
        f"Cross-dataset cross-split    : "
        f"{totals['cross_dataset_cross_split_groups']}"
    )

    print(
        f"Redundant image rate         : "
        f"{totals['redundant_image_rate']}%"
    )

    print(
        f"Scan status                  : "
        f"{summary['scan_status']}"
    )

    print(
        f"Validation status            : "
        f"{summary['validation_status']}"
    )

    print(
        f"\nSummary report: "
        f"{relative_path(SUMMARY_PATH)}"
    )

    print(
        f"Duplicate report: "
        f"{relative_path(DUPLICATE_REPORT_PATH)}"
    )

    print("Dataset modified: False")
    print("Duplicates removed: 0")

    print("=" * 65)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Detect exact duplicate images "
            "using SHA-256."
        )
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASETS,
        default=[
            "dataset1",
            "dataset2",
        ],
        help="Datasets to scan.",
    )

    args = parser.parse_args()

    dataset_names = list(
        dict.fromkeys(args.datasets)
    )

    print("=" * 65)
    print("M5.3 - EXACT DUPLICATE DETECTION")
    print("Hash algorithm: SHA-256")
    print("=" * 65)

    all_records = []
    split_counts = {}

    try:

        for dataset_name in dataset_names:

            records, counts = scan_dataset(
                dataset_name
            )

            all_records.extend(records)

            split_counts[
                dataset_name
            ] = counts

        hash_index, duplicate_groups = (
            find_duplicate_groups(
                all_records
            )
        )

        summary = build_summary(
            dataset_names=dataset_names,
            records=all_records,
            hash_index=hash_index,
            duplicate_groups=duplicate_groups,
            split_counts=split_counts,
        )

        save_reports(
            summary,
            duplicate_groups,
        )

        print_summary(summary)

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as error:

        print(
            f"\nERROR: {error}"
        )

        print("Scan status: FAILED")

        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
