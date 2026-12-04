
import csv
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.preprocessing.validate_dataset3_annotations import (
    validate_label,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ANNOTATION_ROOT = (
    PROJECT_ROOT / "data/annotation/dataset3"
)

SOURCE_ROOT = ANNOTATION_ROOT / "integrated_v4"

OUTPUT_ROOT = ANNOTATION_ROOT / "split_prepared"

MANIFEST_PATH = (
    SOURCE_ROOT / "integration_manifest.csv"
)

REPORT_ROOT = PROJECT_ROOT / "results/preprocessing"

FINAL_VALIDATION_REPORT = (
    REPORT_ROOT
    / "dataset3_annotation_final_validation_summary.json"
)

REPORT_PATH = (
    REPORT_ROOT
    / "dataset3_validation_split_summary.json"
)

RANDOM_SEED = 42

VALIDATION_RATIO = 0.20

CLASSES = ("Unripe", "Ripe")

SPLITS = ("train", "valid", "test")

EXPECTED_COUNTS = {
    "train": {
        "Unripe": 97,
        "Ripe": 125,
    },
    "valid": {
        "Unripe": 24,
        "Ripe": 32,
    },
    "test": {
        "Unripe": 34,
        "Ripe": 40,
    },
}


def file_hash(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def relative_path(path):
    return path.relative_to(
        PROJECT_ROOT
    ).as_posix()


def verify_final_validation():
    with FINAL_VALIDATION_REPORT.open(
        encoding="utf-8"
    ) as file:
        report = json.load(file)

    if not report["approved_for_validation_split"]:
        raise ValueError(
            "Dataset is not approved for validation split."
        )

    if report["annotation_validation_status"] != "COMPLETED":
        raise ValueError(
            "Annotation validation is incomplete."
        )

    if report["approved_dataset"] != relative_path(
        SOURCE_ROOT
    ):
        raise ValueError(
            "Approved dataset path mismatch."
        )

    if file_hash(MANIFEST_PATH) != (
        report["integration_manifest_sha256"]
    ):
        raise ValueError(
            "Approved integration manifest changed."
        )


def load_manifest():
    with MANIFEST_PATH.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        rows = list(reader)
        fields = list(reader.fieldnames or [])

    if len(rows) != 352:
        raise ValueError(
            f"Unexpected image count: {len(rows)}"
        )

    filenames = set()
    hashes = set()
    pixel_hashes = set()

    for row in rows:
        filename = row["filename"]

        if filename in filenames:
            raise ValueError(
                f"Duplicate filename: {filename}"
            )

        filenames.add(filename)

        if row["split"] not in ("train", "test"):
            raise ValueError(
                f"Unexpected original split: {filename}"
            )

        if row["source_class"] not in CLASSES:
            raise ValueError(
                f"Unexpected source class: {filename}"
            )

        image_path = (
            SOURCE_ROOT / row["integrated_image"]
        )

        label_path = (
            SOURCE_ROOT / row["integrated_label"]
        )

        image_digest = file_hash(image_path)

        if image_digest != (
            row["integrated_image_sha256"]
        ):
            raise ValueError(
                f"Image integrity failed: {filename}"
            )

        if file_hash(label_path) != (
            row["integrated_label_sha256"]
        ):
            raise ValueError(
                f"Label integrity failed: {filename}"
            )

        if image_digest in hashes:
            raise ValueError(
                f"Duplicate image hash: {filename}"
            )

        hashes.add(image_digest)

        pixel_digest = row["original_pixel_sha256"]

        if pixel_digest in pixel_hashes:
            raise ValueError(
                f"Duplicate original pixels: {filename}"
            )

        pixel_hashes.add(pixel_digest)

        annotations = validate_label(label_path)

        annotated_classes = {
            annotation["class_name"]
            for annotation in annotations
        }

        if annotated_classes != {
            row["source_class"]
        }:
            raise ValueError(
                f"Class inconsistency: {filename}"
            )

        if len(annotations) != int(
            row["object_count"]
        ):
            raise ValueError(
                f"Object count mismatch: {filename}"
            )

    return rows, fields


def create_stratified_split(rows):
    rng = random.Random(RANDOM_SEED)

    train_rows = [
        row for row in rows
        if row["split"] == "train"
    ]

    test_rows = [
        row for row in rows
        if row["split"] == "test"
    ]

    if len(train_rows) != 278:
        raise ValueError(
            "Expected 278 original training images."
        )

    if len(test_rows) != 74:
        raise ValueError(
            "Expected 74 original testing images."
        )

    assignments = {
        "train": [],
        "valid": [],
        "test": sorted(
            test_rows,
            key=lambda row: row["filename"],
        ),
    }

    for class_name in CLASSES:
        candidates = sorted(
            [
                row
                for row in train_rows
                if row["source_class"] == class_name
            ],
            key=lambda row: row["filename"],
        )

        valid_count = EXPECTED_COUNTS["valid"][class_name]

        selected = rng.sample(
            candidates,
            valid_count,
        )

        selected_names = {
            row["filename"]
            for row in selected
        }

        assignments["valid"].extend(selected)

        assignments["train"].extend(
            row
            for row in candidates
            if row["filename"] not in selected_names
        )

    for split in SPLITS:
        assignments[split].sort(
            key=lambda row: row["filename"]
        )

    return assignments


def verify_assignments(rows, assignments):
    expected_names = {
        row["filename"]
        for row in rows
    }

    all_names = set()

    for split in SPLITS:
        split_rows = assignments[split]

        distribution = Counter(
            row["source_class"]
            for row in split_rows
        )

        if dict(distribution) != EXPECTED_COUNTS[split]:
            raise ValueError(
                f"Unexpected class distribution: {split}"
            )

        for row in split_rows:
            filename = row["filename"]

            if filename in all_names:
                raise ValueError(
                    f"Cross-split overlap: {filename}"
                )

            all_names.add(filename)

            if row["split"] == "test" and split != "test":
                raise ValueError(
                    f"Test image moved: {filename}"
                )

            if row["split"] == "train" and split == "test":
                raise ValueError(
                    f"Training image moved to test: {filename}"
                )

    if all_names != expected_names:
        raise ValueError(
            "Split coverage mismatch."
        )

    original_test = {
        row["filename"]
        for row in rows
        if row["split"] == "test"
    }

    final_test = {
        row["filename"]
        for row in assignments["test"]
    }

    if original_test != final_test:
        raise ValueError(
            "Original test split changed."
        )


def copy_dataset(output_root, assignments, fields):
    manifest_rows = []
    summaries = {}

    for split in SPLITS:
        image_directory = (
            output_root / split / "images"
        )

        label_directory = (
            output_root / split / "labels"
        )

        image_directory.mkdir(parents=True)
        label_directory.mkdir(parents=True)

        image_counts = Counter()
        object_counts = Counter()

        print(f"\nPreparing {split} split...")

        for row in assignments[split]:
            source_image = (
                SOURCE_ROOT / row["integrated_image"]
            )

            source_label = (
                SOURCE_ROOT / row["integrated_label"]
            )

            destination_image = (
                image_directory / source_image.name
            )

            destination_label = (
                label_directory / source_label.name
            )

            if destination_image.exists():
                raise FileExistsError(destination_image)

            if destination_label.exists():
                raise FileExistsError(destination_label)

            shutil.copy2(
                source_image,
                destination_image,
            )

            shutil.copy2(
                source_label,
                destination_label,
            )

            if file_hash(destination_image) != (
                row["integrated_image_sha256"]
            ):
                raise ValueError(
                    f"Copied image integrity failed: "
                    f"{source_image.name}"
                )

            if file_hash(destination_label) != (
                row["integrated_label_sha256"]
            ):
                raise ValueError(
                    f"Copied label integrity failed: "
                    f"{source_label.name}"
                )

            annotations = validate_label(
                destination_label
            )

            image_counts[row["source_class"]] += 1

            object_counts.update(
                annotation["class_name"]
                for annotation in annotations
            )

            output_row = dict(row)

            output_row["original_split"] = row["split"]
            output_row["assigned_split"] = split

            output_row["prepared_image"] = (
                destination_image.relative_to(
                    output_root
                ).as_posix()
            )

            output_row["prepared_label"] = (
                destination_label.relative_to(
                    output_root
                ).as_posix()
            )

            manifest_rows.append(output_row)

        summaries[split] = {
            "images": len(assignments[split]),
            "labels": len(assignments[split]),
            "objects": sum(object_counts.values()),
            "source_class_distribution": {
                name: image_counts[name]
                for name in CLASSES
            },
            "object_class_distribution": {
                name: object_counts[name]
                for name in CLASSES
            },
        }

        print(
            f"Images: {summaries[split]['images']}"
        )

        print(
            f"Objects: {summaries[split]['objects']}"
        )

        print(
            "Image distribution:",
            summaries[split]["source_class_distribution"],
        )

        print(
            "Object distribution:",
            summaries[split]["object_class_distribution"],
        )

    manifest_fields = fields + [
        "original_split",
        "assigned_split",
        "prepared_image",
        "prepared_label",
    ]

    with (
        output_root / "split_manifest.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=manifest_fields,
        )

        writer.writeheader()
        writer.writerows(manifest_rows)

    shutil.copy2(
        SOURCE_ROOT / "classes.txt",
        output_root / "classes.txt",
    )

    return summaries


def main():
    print("=" * 60)
    print("DATASET 3 VALIDATION SPLIT PREPARATION")
    print("=" * 60)

    if OUTPUT_ROOT.exists():
        raise FileExistsError(OUTPUT_ROOT)

    if REPORT_PATH.exists():
        raise FileExistsError(REPORT_PATH)

    verify_final_validation()

    print("Final annotation validation: PASSED")

    rows, fields = load_manifest()

    print("Source integrity: PASSED")

    assignments = create_stratified_split(rows)

    verify_assignments(rows, assignments)

    print("Split assignment checks: PASSED")

    with TemporaryDirectory(
        prefix="dataset3_split_",
        dir=ANNOTATION_ROOT,
    ) as temporary:
        temporary_root = Path(temporary)

        staged_output = (
            temporary_root / "split_prepared"
        )

        summaries = copy_dataset(
            staged_output,
            assignments,
            fields,
        )

        total_images = sum(
            summary["images"]
            for summary in summaries.values()
        )

        total_objects = sum(
            summary["objects"]
            for summary in summaries.values()
        )

        total_classes = Counter()

        for summary in summaries.values():
            total_classes.update(
                summary["object_class_distribution"]
            )

        if total_images != 352:
            raise ValueError(
                "Total image accounting mismatch."
            )

        if total_objects != 363:
            raise ValueError(
                "Total object accounting mismatch."
            )

        if dict(total_classes) != {
            "Unripe": 163,
            "Ripe": 200,
        }:
            raise ValueError(
                "Total class accounting mismatch."
            )

        report = {
            "dataset": "dataset3",
            "stage": "M4.7",
            "source": relative_path(SOURCE_ROOT),
            "destination": relative_path(OUTPUT_ROOT),
            "random_seed": RANDOM_SEED,
            "split_method": "stratified_random_split",
            "stratification": "image_level_source_class",
            "requested_validation_ratio":
                VALIDATION_RATIO,
            "actual_validation_ratio": (
                len(assignments["valid"]) / 278
            ),
            "original_training_images": 278,
            "original_testing_images": 74,
            "splits": summaries,
            "totals": {
                "images": total_images,
                "labels": total_images,
                "objects": total_objects,
                "object_class_distribution":
                    dict(total_classes),
            },
            "split_manifest_sha256": file_hash(
                staged_output / "split_manifest.csv"
            ),
            "cross_split_filename_overlap": 0,
            "original_test_split_preserved": True,
            "image_bytes_preserved": True,
            "label_bytes_preserved": True,
            "raw_data_modified": False,
            "source_dataset_modified": False,
            "near_duplicate_validation_status": "PENDING",
            "split_status": "PROVISIONAL",
            "preparation_status": "COMPLETED",
        }

        staged_output.rename(OUTPUT_ROOT)

        try:
            REPORT_ROOT.mkdir(
                parents=True,
                exist_ok=True,
            )

            with REPORT_PATH.open(
                "x",
                encoding="utf-8",
            ) as file:
                json.dump(report, file, indent=4)
                file.write("\n")

        except Exception:
            shutil.rmtree(OUTPUT_ROOT)
            raise

    print("\n" + "=" * 60)
    print("VALIDATION SPLIT PREPARATION COMPLETED")
    print("=" * 60)

    for split in SPLITS:
        print(
            f"{split.upper()}: "
            f"{summaries[split]['images']} images | "
            f"{summaries[split]['objects']} objects"
        )

    print(f"Total images: {total_images}")
    print(f"Total labels: {total_images}")
    print(f"Total objects: {total_objects}")
    print(f"Object distribution: {dict(total_classes)}")

    print("Cross-split filename overlap: 0")
    print("Original test split preserved: True")
    print("Source dataset modified: False")
    print("Near-duplicate validation: PENDING")
    print("Split status: PROVISIONAL")
    print("Preparation status: COMPLETED")

    print(f"\nOutput: {relative_path(OUTPUT_ROOT)}")
    print(f"Report: {relative_path(REPORT_PATH)}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
    ) as error:
        print(f"\n[ERROR] {error}")
        raise SystemExit(1)
