
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from scripts.preprocessing.validate_dataset3_annotations import (
    validate_image,
    validate_label,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_ROOT = (
    PROJECT_ROOT
    / "data/annotation/dataset3/split_prepared"
)

PROCESSED_ROOT = (
    PROJECT_ROOT / "data/processed"
)

OUTPUT_ROOT = PROCESSED_ROOT / "dataset3"

REPORT_ROOT = (
    PROJECT_ROOT / "results/preprocessing"
)

MANIFEST_PATH = (
    SOURCE_ROOT / "split_manifest.csv"
)

SPLIT_REPORT_PATH = (
    REPORT_ROOT
    / "dataset3_validation_split_summary.json"
)

REPORT_PATH = (
    REPORT_ROOT / "dataset3_summary.json"
)

CONFIG_PATH = (
    PROJECT_ROOT / "configs/class_mapping.yaml"
)

SPLITS = ("train", "valid", "test")

TARGET_CLASSES = {
    0: "Unripe",
    1: "Ripe",
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

EXPECTED = {
    "train": {
        "images": 222,
        "objects": 231,
        "Unripe": 103,
        "Ripe": 128,
    },
    "valid": {
        "images": 56,
        "objects": 58,
        "Unripe": 26,
        "Ripe": 32,
    },
    "test": {
        "images": 74,
        "objects": 74,
        "Unripe": 34,
        "Ripe": 40,
    },
}


def relative_path(path):
    return path.relative_to(
        PROJECT_ROOT
    ).as_posix()


def file_hash(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_class_config():
    with CONFIG_PATH.open(
        encoding="utf-8"
    ) as file:
        config = yaml.safe_load(file)

    names = config["names"]

    if isinstance(names, list):
        names = dict(enumerate(names))
    else:
        names = {
            int(key): value
            for key, value in names.items()
        }

    if (
        config["nc"] != 2
        or names != TARGET_CLASSES
    ):
        raise ValueError(
            "Unexpected target class configuration"
        )

    return config


def verify_split_report():
    with SPLIT_REPORT_PATH.open(
        encoding="utf-8"
    ) as file:
        report = json.load(file)

    if report["preparation_status"] != "COMPLETED":
        raise ValueError(
            "Validation split preparation is incomplete"
        )

    if report["destination"] != relative_path(
        SOURCE_ROOT
    ):
        raise ValueError(
            "Split report source mismatch"
        )

    if not report["original_test_split_preserved"]:
        raise ValueError(
            "Original test split was not preserved"
        )

    if report["cross_split_filename_overlap"] != 0:
        raise ValueError(
            "Cross-split filename overlap detected"
        )

    if file_hash(MANIFEST_PATH) != (
        report["split_manifest_sha256"]
    ):
        raise ValueError(
            "Split manifest integrity check failed"
        )

    for split in SPLITS:
        summary = report["splits"][split]
        expected = EXPECTED[split]

        if summary["images"] != expected["images"]:
            raise ValueError(
                f"{split}: Image count mismatch"
            )

        if summary["labels"] != expected["images"]:
            raise ValueError(
                f"{split}: Label count mismatch"
            )

        if summary["objects"] != expected["objects"]:
            raise ValueError(
                f"{split}: Object count mismatch"
            )

        for name in TARGET_CLASSES.values():
            if summary[
                "object_class_distribution"
            ][name] != expected[name]:
                raise ValueError(
                    f"{split}: Class count mismatch"
                )

    return report


def load_manifest():
    with MANIFEST_PATH.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 352:
        raise ValueError(
            f"Expected 352 manifest rows, "
            f"found {len(rows)}"
        )

    seen_names = set()
    seen_images = set()
    seen_labels = set()
    seen_hashes = set()
    seen_pixels = set()

    for row in rows:
        filename = row["filename"]
        assigned_split = row["assigned_split"]
        original_split = row["original_split"]

        if filename in seen_names:
            raise ValueError(
                f"Duplicate filename: {filename}"
            )

        seen_names.add(filename)

        if assigned_split not in SPLITS:
            raise ValueError(
                f"Invalid assigned split: {filename}"
            )

        if original_split not in ("train", "test"):
            raise ValueError(
                f"Invalid original split: {filename}"
            )

        if (
            original_split == "test"
            and assigned_split != "test"
        ):
            raise ValueError(
                f"Test image moved: {filename}"
            )

        if (
            original_split == "train"
            and assigned_split == "test"
        ):
            raise ValueError(
                f"Training image moved to test: {filename}"
            )

        if row["source_class"] not in (
            TARGET_CLASSES.values()
        ):
            raise ValueError(
                f"Unexpected source class: {filename}"
            )

        image_path = (
            SOURCE_ROOT / row["prepared_image"]
        ).resolve()

        label_path = (
            SOURCE_ROOT / row["prepared_label"]
        ).resolve()

        expected_image_directory = (
            SOURCE_ROOT / assigned_split / "images"
        ).resolve()

        expected_label_directory = (
            SOURCE_ROOT / assigned_split / "labels"
        ).resolve()

        if image_path.parent != expected_image_directory:
            raise ValueError(
                f"Unexpected image path: {filename}"
            )

        if label_path.parent != expected_label_directory:
            raise ValueError(
                f"Unexpected label path: {filename}"
            )

        if not (
            image_path.stem
            == label_path.stem
            == Path(filename).stem
        ):
            raise ValueError(
                f"Image-label filename mismatch: {filename}"
            )

        if image_path in seen_images:
            raise ValueError(
                f"Repeated image path: {image_path}"
            )

        if label_path in seen_labels:
            raise ValueError(
                f"Repeated label path: {label_path}"
            )

        seen_images.add(image_path)
        seen_labels.add(label_path)

        image_digest = row["integrated_image_sha256"]
        pixel_digest = row["original_pixel_sha256"]

        if image_digest in seen_hashes:
            raise ValueError(
                f"Duplicate image hash: {filename}"
            )

        if pixel_digest in seen_pixels:
            raise ValueError(
                f"Duplicate original pixels: {filename}"
            )

        seen_hashes.add(image_digest)
        seen_pixels.add(pixel_digest)

    return rows


def collect_files(directory, extensions):
    if not directory.is_dir():
        raise FileNotFoundError(directory)

    files = {}

    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue

        if path.suffix.lower() not in extensions:
            continue

        if path.stem in files:
            raise ValueError(
                f"Duplicate file stem: {path.stem}"
            )

        files[path.stem] = path

    return files


def verify_source_structure(rows):
    for split in SPLITS:
        split_rows = [
            row for row in rows
            if row["assigned_split"] == split
        ]

        images = collect_files(
            SOURCE_ROOT / split / "images",
            IMAGE_EXTENSIONS,
        )

        labels = collect_files(
            SOURCE_ROOT / split / "labels",
            {".txt"},
        )

        if set(images) != set(labels):
            raise ValueError(
                f"{split}: Missing or orphan labels"
            )

        expected_stems = {
            Path(row["filename"]).stem
            for row in split_rows
        }

        if set(images) != expected_stems:
            raise ValueError(
                f"{split}: Manifest coverage mismatch"
            )

        if len(images) != EXPECTED[split]["images"]:
            raise ValueError(
                f"{split}: Unexpected source image count"
            )


def verify_source_pair(row):
    image_path = (
        SOURCE_ROOT / row["prepared_image"]
    )

    label_path = (
        SOURCE_ROOT / row["prepared_label"]
    )

    if file_hash(image_path) != (
        row["integrated_image_sha256"]
    ):
        raise ValueError(
            f"Image integrity failed: {image_path.name}"
        )

    if file_hash(label_path) != (
        row["integrated_label_sha256"]
    ):
        raise ValueError(
            f"Label integrity failed: {label_path.name}"
        )

    info = validate_image(image_path)

    if info["pixel_sha256"] != (
        row["exported_pixel_sha256"]
    ):
        raise ValueError(
            f"Pixel integrity failed: {image_path.name}"
        )

    if (
        info["width"] != int(row["width"])
        or info["height"] != int(row["height"])
    ):
        raise ValueError(
            f"Image dimensions changed: {image_path.name}"
        )

    annotations = validate_label(label_path)

    if len(annotations) != int(row["object_count"]):
        raise ValueError(
            f"Object count mismatch: {label_path.name}"
        )

    annotated_classes = {
        item["class_name"]
        for item in annotations
    }

    if annotated_classes != {row["source_class"]}:
        raise ValueError(
            f"Class consistency failed: {image_path.name}"
        )

    return image_path, label_path, annotations


def process_split(
    split,
    rows,
    output_root,
    seen_pixel_hashes,
):
    split_rows = sorted(
        [
            row for row in rows
            if row["assigned_split"] == split
        ],
        key=lambda row: row["filename"],
    )

    image_directory = (
        output_root / split / "images"
    )

    label_directory = (
        output_root / split / "labels"
    )

    image_directory.mkdir(parents=True)
    label_directory.mkdir(parents=True)

    object_counts = Counter()
    image_counts = Counter()

    mixed_class_images = 0

    print(f"\nProcessing {split} split...")

    for row in split_rows:
        image_path, label_path, annotations = (
            verify_source_pair(row)
        )

        pixel_digest = row["exported_pixel_sha256"]

        if pixel_digest in seen_pixel_hashes:
            raise ValueError(
                f"Duplicate integrated pixels: "
                f"{image_path.name}"
            )

        seen_pixel_hashes.add(pixel_digest)

        destination_image = (
            image_directory / image_path.name
        )

        destination_label = (
            label_directory / label_path.name
        )

        if (
            destination_image.exists()
            or destination_label.exists()
        ):
            raise FileExistsError(
                f"Destination already exists: "
                f"{image_path.name}"
            )

        shutil.copy2(
            image_path,
            destination_image,
        )

        shutil.copy2(
            label_path,
            destination_label,
        )

        if file_hash(destination_image) != (
            row["integrated_image_sha256"]
        ):
            raise ValueError(
                f"Copied image verification failed: "
                f"{image_path.name}"
            )

        if file_hash(destination_label) != (
            row["integrated_label_sha256"]
        ):
            raise ValueError(
                f"Copied label verification failed: "
                f"{label_path.name}"
            )

        object_counts.update(
            item["class_id"]
            for item in annotations
        )

        classes_in_image = {
            item["class_id"]
            for item in annotations
        }

        image_counts.update(
            classes_in_image
        )

        if len(classes_in_image) > 1:
            mixed_class_images += 1

    image_count = len(split_rows)
    object_count = sum(object_counts.values())

    expected = EXPECTED[split]

    if image_count != expected["images"]:
        raise ValueError(
            f"{split}: Unexpected processed image count"
        )

    if object_count != expected["objects"]:
        raise ValueError(
            f"{split}: Unexpected processed object count"
        )

    for class_id, name in TARGET_CLASSES.items():
        if object_counts[class_id] != expected[name]:
            raise ValueError(
                f"{split}: Unexpected {name} count"
            )

    class_distribution = {
        class_id: object_counts[class_id]
        for class_id in TARGET_CLASSES
    }

    summary = {
        "original_images": image_count,
        "retained_images": image_count,
        "excluded_images": 0,
        "mixed_class_images": mixed_class_images,
        "original_objects": object_count,
        "retained_objects": object_count,
        "removed_objects": 0,
        "original_class_counts":
            class_distribution,
        "target_class_counts":
            class_distribution,
        "images_per_target_class": {
            class_id: image_counts[class_id]
            for class_id in TARGET_CLASSES
        },
        "excluded_filenames": [],
    }

    print(f"Original images: {image_count}")
    print(f"Retained images: {image_count}")
    print("Excluded images: 0")
    print(f"Retained objects: {object_count}")

    print(
        "Object class distribution:",
        {
            TARGET_CLASSES[class_id]: count
            for class_id, count
            in class_distribution.items()
        },
    )

    return summary


def create_dataset_yaml(output_root):
    config = {
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 2,
        "names": TARGET_CLASSES,
    }

    with (
        output_root / "data.yaml"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:
        yaml.safe_dump(
            config,
            file,
            sort_keys=False,
        )


def aggregate_statistics(split_reports):
    totals = {
        "original_images": 0,
        "retained_images": 0,
        "excluded_images": 0,
        "mixed_class_images": 0,
        "original_objects": 0,
        "retained_objects": 0,
        "removed_objects": 0,
    }

    original_counts = Counter()
    target_counts = Counter()
    image_counts = Counter()

    for summary in split_reports.values():
        for key in totals:
            totals[key] += summary[key]

        original_counts.update(
            summary["original_class_counts"]
        )

        target_counts.update(
            summary["target_class_counts"]
        )

        image_counts.update(
            summary["images_per_target_class"]
        )

    totals["original_class_counts"] = {
        class_id: original_counts[class_id]
        for class_id in TARGET_CLASSES
    }

    totals["target_class_counts"] = {
        class_id: target_counts[class_id]
        for class_id in TARGET_CLASSES
    }

    totals["images_per_target_class"] = {
        class_id: image_counts[class_id]
        for class_id in TARGET_CLASSES
    }

    totals["image_retention_rate"] = (
        totals["retained_images"]
        / totals["original_images"]
        * 100
    )

    totals["object_retention_rate"] = (
        totals["retained_objects"]
        / totals["original_objects"]
        * 100
    )

    return totals


def verify_processed_structure(
    output_root,
    split_reports,
):
    for split in SPLITS:
        images = collect_files(
            output_root / split / "images",
            IMAGE_EXTENSIONS,
        )

        labels = collect_files(
            output_root / split / "labels",
            {".txt"},
        )

        if set(images) != set(labels):
            raise ValueError(
                f"{split}: Processed pairing failed"
            )

        if len(images) != (
            split_reports[split]["retained_images"]
        ):
            raise ValueError(
                f"{split}: Processed coverage failed"
            )

    with (
        output_root / "data.yaml"
    ).open(
        encoding="utf-8"
    ) as file:
        config = yaml.safe_load(file)

    if config != {
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 2,
        "names": TARGET_CLASSES,
    }:
        raise ValueError(
            "Processed data.yaml validation failed"
        )


def main():
    print("=" * 60)
    print("DATASET 3 PREPROCESSING")
    print("=" * 60)

    if OUTPUT_ROOT.exists():
        raise FileExistsError(OUTPUT_ROOT)

    if REPORT_PATH.exists():
        raise FileExistsError(REPORT_PATH)

    class_config = load_class_config()
    split_report = verify_split_report()

    print("Class mapping configuration: PASSED")
    print("Validation split report: PASSED")

    rows = load_manifest()

    verify_source_structure(rows)

    print("Source structure: PASSED")

    PROCESSED_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    split_reports = {}
    seen_pixel_hashes = set()

    with TemporaryDirectory(
        prefix="dataset3_preprocessing_",
        dir=PROCESSED_ROOT,
    ) as temporary:
        staged_output = (
            Path(temporary) / "dataset3"
        )

        for split in SPLITS:
            split_reports[split] = process_split(
                split,
                rows,
                staged_output,
                seen_pixel_hashes,
            )

        create_dataset_yaml(staged_output)

        verify_processed_structure(
            staged_output,
            split_reports,
        )

        totals = aggregate_statistics(
            split_reports
        )

        if totals["retained_images"] != 352:
            raise ValueError(
                "Final image accounting mismatch"
            )

        if totals["retained_objects"] != 363:
            raise ValueError(
                "Final object accounting mismatch"
            )

        if totals["target_class_counts"] != {
            0: 163,
            1: 200,
        }:
            raise ValueError(
                "Final class accounting mismatch"
            )

        report = {
            "dataset": "dataset3",
            "stage": "M4.8",
            "mapping_version": class_config.get(
                "version"
            ),
            "strategy": class_config.get(
                "strategy"
            ),
            "target_classes": TARGET_CLASSES,
            "source": relative_path(SOURCE_ROOT),
            "destination": relative_path(OUTPUT_ROOT),
            "source_annotation_revision": "v4",
            "source_split_manifest_sha256":
                file_hash(MANIFEST_PATH),
            "source_split_report_sha256":
                file_hash(SPLIT_REPORT_PATH),
            "splits": split_reports,
            "totals": totals,
            "statistics_scope": (
                "Input and retention statistics refer to "
                "the validated and split-prepared Dataset 3, "
                "not the original raw classification dataset."
            ),
            "random_seed": split_report["random_seed"],
            "original_test_split_preserved": True,
            "split_assignments_preserved": True,
            "image_bytes_preserved": True,
            "label_bytes_preserved": True,
            "bounding_box_coordinates_preserved": True,
            "class_remapping_applied": False,
            "resize_applied": False,
            "augmentation_applied": False,
            "raw_data_modified": False,
            "source_dataset_modified": False,
            "exact_file_duplicate_groups": 0,
            "pixel_duplicate_groups": 0,
            "near_duplicate_validation_status": "PENDING",
            "split_status": "PROVISIONAL",
            "validation_status": (
                "Preliminary preprocessing checks only. "
                "Near-duplicate and leakage checks are pending."
            ),
            "preprocessing_status": "COMPLETED",
        }

        staged_output.rename(OUTPUT_ROOT)

        report_created = False

        try:
            with REPORT_PATH.open(
                "x",
                encoding="utf-8",
            ) as file:
                report_created = True

                json.dump(
                    report,
                    file,
                    indent=4,
                )

                file.write("\n")

        except Exception:
            shutil.rmtree(OUTPUT_ROOT)

            if report_created:
                REPORT_PATH.unlink(missing_ok=True)

            raise

    print("\n" + "=" * 60)
    print("DATASET 3 PREPROCESSING COMPLETED")
    print("=" * 60)

    for split in SPLITS:
        summary = split_reports[split]

        print(
            f"{split.upper()}: "
            f"{summary['retained_images']} images | "
            f"{summary['retained_objects']} objects"
        )

    print(
        f"Total images: {totals['retained_images']}"
    )

    print(
        f"Total labels: {totals['retained_images']}"
    )

    print(
        f"Total objects: {totals['retained_objects']}"
    )

    print("Unripe objects: 163")
    print("Ripe objects: 200")
    print("Excluded images: 0")
    print("Removed objects: 0")
    print("Image retention rate: 100.00%")
    print("Object retention rate: 100.00%")
    print("Dataset configuration: PASSED")
    print("Original test split preserved: True")
    print("Raw data modified: False")
    print("Near-duplicate validation: PENDING")
    print("Split status: PROVISIONAL")
    print("Preprocessing status: COMPLETED")

    print(
        f"\nOutput: {relative_path(OUTPUT_ROOT)}"
    )

    print(
        f"Report: {relative_path(REPORT_PATH)}"
    )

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
