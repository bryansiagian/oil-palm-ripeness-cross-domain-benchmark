
import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.preprocessing.common import (
    IMAGE_EXTENSIONS,
    parse_annotation,
    validate_image,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"

PREPROCESSING_REPORT_ROOT = (
    PROJECT_ROOT / "results" / "preprocessing"
)

VALIDATION_REPORT_ROOT = (
    PROJECT_ROOT / "results" / "validation"
)

DATASETS = ("dataset1", "dataset2", "dataset3")

SPLITS = ("train", "valid", "test")

TARGET_CLASSES = {
    0: "Unripe",
    1: "Ripe",
}


def relative_path(path):
    return path.relative_to(PROJECT_ROOT).as_posix()


def normalize_class_counts(counts):
    """
    Normalize class statistics from either class-name
    keys or class-ID keys into canonical class names.
    """

    if not isinstance(counts, dict):
        raise ValueError(
            "Class counts must be a dictionary."
        )

    aliases = {
        "0": "Unripe",
        "1": "Ripe",
        0: "Unripe",
        1: "Ripe",
        "Unripe": "Unripe",
        "Ripe": "Ripe",
    }

    normalized = {}

    for key, count in counts.items():

        if key not in aliases:
            raise ValueError(
                f"Unknown class count key: {key}"
            )

        class_name = aliases[key]

        if class_name in normalized:
            raise ValueError(
                f"Duplicate class count key: {class_name}"
            )

        if type(count) is not int or count < 0:
            raise ValueError(
                f"Invalid count for {class_name}: {count}"
            )

        normalized[class_name] = count

    expected_classes = set(TARGET_CLASSES.values())

    if set(normalized) != expected_classes:
        raise ValueError(
            "Incomplete target class statistics."
        )

    return {
        name: normalized[name]
        for name in TARGET_CLASSES.values()
    }


def collect_files(directory, extensions):
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Directory not found: {directory}"
        )

    files = {}

    for path in sorted(directory.iterdir()):

        if not path.is_file():
            continue

        if path.suffix.lower() not in extensions:
            continue

        if path.stem in files:
            raise ValueError(
                f"Duplicate filename stem: {path}"
            )

        files[path.stem] = path

    return files


def load_preprocessing_report(dataset_name):
    report_path = (
        PREPROCESSING_REPORT_ROOT
        / f"{dataset_name}_summary.json"
    )

    if not report_path.is_file():
        raise FileNotFoundError(
            f"Missing preprocessing report: {report_path}"
        )

    with report_path.open(
        "r", encoding="utf-8"
    ) as file:
        report = json.load(file)

    if report.get("dataset") != dataset_name:
        raise ValueError(
            "Preprocessing report dataset mismatch."
        )

    sections = [
        report["splits"][split]
        for split in SPLITS
    ]

    sections.append(report["totals"])

    for section in sections:

        section["target_class_counts"] = (
            normalize_class_counts(
                section["target_class_counts"]
            )
        )

        for field in (
            "retained_images",
            "retained_objects",
        ):
            if (
                type(section[field]) is not int
                or section[field] <= 0
            ):
                raise ValueError(
                    f"Invalid preprocessing count: {field}"
                )

        if sum(
            section["target_class_counts"].values()
        ) != section["retained_objects"]:
            raise ValueError(
                "Preprocessing class counts do not match "
                "retained object count."
            )

    return report


def validate_label(label_path):
    errors = []
    duplicate_boxes = []
    class_counts = Counter()

    seen_boxes = set()
    valid_objects = 0
    total_rows = 0

    try:
        lines = label_path.read_text(
            encoding="utf-8"
        ).splitlines()

    except (OSError, UnicodeError) as error:
        return {
            "total_rows": 0,
            "valid_objects": 0,
            "class_counts": {},
            "errors": [str(error)],
            "duplicate_boxes": [],
        }

    for line_number, line in enumerate(
        lines, start=1
    ):

        if not line.strip():
            continue

        total_rows += 1

        try:
            class_id, coordinates = parse_annotation(
                line,
                label_path,
                line_number,
            )

            if class_id not in TARGET_CLASSES:
                raise ValueError(
                    f"Invalid target class ID: {class_id}"
                )

            box = tuple(
                float(value)
                for value in coordinates
            )

            annotation_key = (class_id, *box)

            if annotation_key in seen_boxes:
                duplicate_boxes.append({
                    "file": relative_path(label_path),
                    "line": line_number,
                    "class_id": class_id,
                    "coordinates": list(box),
                })

            seen_boxes.add(annotation_key)

            valid_objects += 1
            class_counts[class_id] += 1

        except ValueError as error:
            errors.append(
                f"Line {line_number}: {error}"
            )

    if total_rows == 0:
        errors.append("Empty annotation file.")

    return {
        "total_rows": total_rows,
        "valid_objects": valid_objects,
        "class_counts": dict(class_counts),
        "errors": errors,
        "duplicate_boxes": duplicate_boxes,
    }


def validate_split(
    dataset_root,
    split,
    expected,
):
    print(f"\n  Validating {split} split...")

    split_root = dataset_root / split

    images = collect_files(
        split_root / "images",
        IMAGE_EXTENSIONS,
    )

    labels = collect_files(
        split_root / "labels",
        {".txt"},
    )

    corrupted_images = []
    invalid_labels = []
    duplicate_boxes = []
    errors = []

    class_counts = Counter()

    valid_images = 0
    valid_labels = 0
    valid_objects = 0
    total_annotation_rows = 0

    missing_labels = sorted(
        set(images) - set(labels)
    )

    orphan_labels = sorted(
        set(labels) - set(images)
    )

    if missing_labels:
        errors.append(
            f"Missing labels: {len(missing_labels)}"
        )

    if orphan_labels:
        errors.append(
            f"Orphan labels: {len(orphan_labels)}"
        )

    if not images:
        errors.append("No images found.")

    if not labels:
        errors.append("No labels found.")

    for index, image_path in enumerate(
        images.values(),
        start=1,
    ):
        try:
            validate_image(image_path)
            valid_images += 1

        except Exception as error:
            corrupted_images.append({
                "file": relative_path(image_path),
                "error": str(error),
            })

        if index % 500 == 0 or index == len(images):
            print(
                f"    Images checked: "
                f"{index}/{len(images)}"
            )

    for label_path in labels.values():

        result = validate_label(label_path)

        total_annotation_rows += result[
            "total_rows"
        ]

        valid_objects += result[
            "valid_objects"
        ]

        class_counts.update(
            result["class_counts"]
        )

        duplicate_boxes.extend(
            result["duplicate_boxes"]
        )

        if result["errors"]:
            invalid_labels.append({
                "file": relative_path(label_path),
                "errors": result["errors"],
            })

        else:
            valid_labels += 1

    actual_class_counts = {
        class_name: class_counts[class_id]
        for class_id, class_name
        in TARGET_CLASSES.items()
    }

    expected_images = expected[
        "retained_images"
    ]

    expected_objects = expected[
        "retained_objects"
    ]

    expected_class_counts = expected[
        "target_class_counts"
    ]

    if len(images) != expected_images:
        errors.append(
            f"Image count mismatch: "
            f"expected {expected_images}, "
            f"found {len(images)}"
        )

    if valid_objects != expected_objects:
        errors.append(
            f"Object count mismatch: "
            f"expected {expected_objects}, "
            f"found {valid_objects}"
        )

    for class_name in TARGET_CLASSES.values():

        expected_count = expected_class_counts[
            class_name
        ]

        actual_count = actual_class_counts[
            class_name
        ]

        if actual_count != expected_count:
            errors.append(
                f"{class_name} count mismatch: "
                f"expected {expected_count}, "
                f"found {actual_count}"
            )

    if corrupted_images:
        errors.append(
            f"Corrupted images: "
            f"{len(corrupted_images)}"
        )

    if invalid_labels:
        errors.append(
            f"Invalid labels: "
            f"{len(invalid_labels)}"
        )

    if duplicate_boxes:
        errors.append(
            f"Duplicate bounding boxes: "
            f"{len(duplicate_boxes)}"
        )

    status = "FAILED" if errors else "PASSED"

    print(f"    Valid images : {valid_images}")
    print(f"    Valid labels : {valid_labels}")
    print(f"    Valid objects: {valid_objects}")
    print(f"    Unripe       : {class_counts[0]}")
    print(f"    Ripe         : {class_counts[1]}")
    print(f"    Status       : {status}")

    for error in errors:
        print(f"    ERROR: {error}")

    return {
        "split": split,
        "images": len(images),
        "labels": len(labels),
        "valid_images": valid_images,
        "valid_labels": valid_labels,
        "total_annotation_rows": total_annotation_rows,
        "valid_objects": valid_objects,
        "expected_images": expected_images,
        "expected_objects": expected_objects,
        "class_counts": actual_class_counts,
        "expected_class_counts": expected_class_counts,
        "missing_labels": missing_labels,
        "orphan_labels": orphan_labels,
        "corrupted_images": corrupted_images,
        "invalid_labels": invalid_labels,
        "duplicate_boxes": duplicate_boxes,
        "errors": errors,
        "status": status,
    }


def validate_dataset(dataset_name):

    print("\n" + "=" * 65)
    print(f"VALIDATING {dataset_name.upper()}")
    print("=" * 65)

    dataset_root = PROCESSED_ROOT / dataset_name

    preprocessing_report = load_preprocessing_report(
        dataset_name
    )

    split_results = {}

    for split in SPLITS:

        split_results[split] = validate_split(
            dataset_root=dataset_root,
            split=split,
            expected=preprocessing_report[
                "splits"
            ][split],
        )

    totals = {
        field: sum(
            result[field]
            for result in split_results.values()
        )
        for field in (
            "images",
            "labels",
            "valid_images",
            "valid_labels",
            "total_annotation_rows",
            "valid_objects",
        )
    }

    for field in (
        "corrupted_images",
        "invalid_labels",
        "duplicate_boxes",
        "missing_labels",
        "orphan_labels",
    ):
        totals[field] = sum(
            len(result[field])
            for result in split_results.values()
        )

    totals["class_counts"] = {
        class_name: sum(
            result["class_counts"][class_name]
            for result in split_results.values()
        )
        for class_name in TARGET_CLASSES.values()
    }

    errors = []

    expected_totals = preprocessing_report[
        "totals"
    ]

    if totals["images"] != expected_totals[
        "retained_images"
    ]:
        errors.append(
            "Dataset total image count mismatch."
        )

    if totals["valid_objects"] != expected_totals[
        "retained_objects"
    ]:
        errors.append(
            "Dataset total object count mismatch."
        )

    if totals["class_counts"] != expected_totals[
        "target_class_counts"
    ]:
        errors.append(
            "Dataset total class count mismatch."
        )

    passed = (
        not errors
        and all(
            result["status"] == "PASSED"
            for result in split_results.values()
        )
    )

    status = "PASSED" if passed else "FAILED"

    print(f"\nDataset status: {status}")

    for error in errors:
        print(f"ERROR: {error}")

    return {
        "dataset": dataset_name,
        "directory": relative_path(dataset_root),
        "splits": split_results,
        "totals": totals,
        "errors": errors,
        "status": status,
    }


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Validate processed images "
            "and YOLO bounding boxes."
        )
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASETS,
        default=list(DATASETS),
        help="Datasets to validate.",
    )

    args = parser.parse_args()

    dataset_names = list(
        dict.fromkeys(args.datasets)
    )

    print("=" * 65)
    print("M5.2 - IMAGE AND BOUNDING BOX VALIDATION")
    print("=" * 65)

    results = {}
    execution_errors = {}

    for name in dataset_names:

        try:
            results[name] = validate_dataset(name)

        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
        ) as error:
            execution_errors[name] = str(error)
            print(f"\nERROR [{name}]: {error}")

    numeric_fields = (
        "images",
        "labels",
        "valid_images",
        "valid_labels",
        "total_annotation_rows",
        "valid_objects",
        "corrupted_images",
        "invalid_labels",
        "duplicate_boxes",
        "missing_labels",
        "orphan_labels",
    )

    totals = {
        field: sum(
            result["totals"][field]
            for result in results.values()
        )
        for field in numeric_fields
    }

    totals["class_counts"] = {
        class_name: sum(
            result["totals"]["class_counts"][class_name]
            for result in results.values()
        )
        for class_name in TARGET_CLASSES.values()
    }

    passed = (
        not execution_errors
        and len(results) == len(dataset_names)
        and all(
            result["status"] == "PASSED"
            for result in results.values()
        )
    )

    summary = {
        "validation_stage": "M5.2",
        "validation_type": "image_and_bounding_box",
        "requested_datasets": dataset_names,
        "datasets": results,
        "execution_errors": execution_errors,
        "totals": totals,
        "dataset_modified": False,
        "validation_status": (
            "PASSED" if passed else "FAILED"
        ),
    }

    VALIDATION_REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        VALIDATION_REPORT_ROOT
        / "annotation_validation_summary.json"
    )

    report_path.write_text(
        json.dumps(summary, indent=4) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    print(f"Datasets requested  : {len(dataset_names)}")
    print(f"Datasets checked    : {len(results)}")
    print(f"Total images        : {totals['images']}")
    print(f"Valid images        : {totals['valid_images']}")
    print(f"Total labels        : {totals['labels']}")
    print(f"Valid labels        : {totals['valid_labels']}")
    print(f"Valid objects       : {totals['valid_objects']}")
    print(f"Corrupted images    : {totals['corrupted_images']}")
    print(f"Invalid labels      : {totals['invalid_labels']}")
    print(f"Duplicate boxes     : {totals['duplicate_boxes']}")
    print(f"Missing labels      : {totals['missing_labels']}")
    print(f"Orphan labels       : {totals['orphan_labels']}")
    print(f"Unripe objects      : {totals['class_counts']['Unripe']}")
    print(f"Ripe objects        : {totals['class_counts']['Ripe']}")
    print(f"Validation status   : {summary['validation_status']}")

    print(f"\nReport saved: {relative_path(report_path)}")
    print("Dataset modified: False")
    print("=" * 65)

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
