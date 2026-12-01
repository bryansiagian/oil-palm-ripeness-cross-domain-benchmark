
import argparse
import json
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"

PREPROCESSING_REPORT_ROOT = (
    PROJECT_ROOT / "results" / "preprocessing"
)

VALIDATION_REPORT_ROOT = (
    PROJECT_ROOT / "results" / "validation"
)

SPLITS = ("train", "valid", "test")

DATASETS = ("dataset1", "dataset2", "dataset3")

TARGET_CLASSES = {
    0: "Unripe",
    1: "Ripe",
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
}

EXPECTED_YAML = {
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": 2,
    "names": TARGET_CLASSES,
}


def relative_path(path):
    return path.relative_to(PROJECT_ROOT).as_posix()


def collect_files(directory, extensions, errors):
    files = {}

    if not directory.is_dir():
        errors.append(
            f"Missing directory: {relative_path(directory)}"
        )
        return files

    for path in sorted(directory.iterdir()):

        if not path.is_file():
            errors.append(
                f"Unexpected directory: {relative_path(path)}"
            )
            continue

        if path.suffix.lower() not in extensions:
            errors.append(
                f"Unexpected file: {relative_path(path)}"
            )
            continue

        stem = path.stem

        if stem in files:
            errors.append(
                f"Duplicate filename stem: {relative_path(path)}"
            )
            continue

        files[stem] = path

    return files


def validate_yaml(dataset_root, errors):
    yaml_path = dataset_root / "data.yaml"

    if not yaml_path.is_file():
        errors.append(
            f"Missing YAML: {relative_path(yaml_path)}"
        )
        return False

    try:
        with yaml_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

    except (OSError, yaml.YAMLError) as error:
        errors.append(f"Invalid YAML: {error}")
        return False

    if not isinstance(config, dict):
        errors.append("Dataset YAML must contain a mapping.")
        return False

    valid = True

    for key, expected_value in EXPECTED_YAML.items():

        actual_value = config.get(key)

        if actual_value != expected_value:
            errors.append(
                f"Invalid YAML field '{key}': "
                f"expected {expected_value}, "
                f"found {actual_value}"
            )
            valid = False

    if "path" in config:
        errors.append(
            "Unexpected path override in dataset YAML."
        )
        valid = False

    return valid


def load_preprocessing_report(dataset_name, errors):
    report_path = (
        PREPROCESSING_REPORT_ROOT
        / f"{dataset_name}_summary.json"
    )

    if not report_path.is_file():
        errors.append(
            f"Missing preprocessing report: "
            f"{relative_path(report_path)}"
        )
        return None

    try:
        with report_path.open(
            "r", encoding="utf-8"
        ) as file:
            report = json.load(file)

        if not isinstance(report, dict):
            raise ValueError(
                "Report must contain a JSON object."
            )

        if report.get("dataset") != dataset_name:
            raise ValueError(
                "Dataset name does not match report."
            )

        return report

    except (OSError, ValueError) as error:
        errors.append(
            f"Invalid preprocessing report: {error}"
        )
        return None


def validate_split(dataset_root, split, expected_images):
    errors = []

    split_root = dataset_root / split

    image_directory = split_root / "images"
    label_directory = split_root / "labels"

    images = collect_files(
        image_directory,
        IMAGE_EXTENSIONS,
        errors,
    )

    labels = collect_files(
        label_directory,
        {".txt"},
        errors,
    )

    image_stems = set(images)
    label_stems = set(labels)

    missing_labels = sorted(
        image_stems - label_stems
    )

    orphan_labels = sorted(
        label_stems - image_stems
    )

    empty_images = []
    empty_labels = []

    for path in images.values():
        try:
            if path.stat().st_size == 0:
                empty_images.append(path.name)

        except OSError as error:
            errors.append(
                f"Cannot inspect image {path.name}: {error}"
            )

    for path in labels.values():
        try:
            content = path.read_text(
                encoding="utf-8"
            )

            if not content.strip():
                empty_labels.append(path.name)

        except (OSError, UnicodeError) as error:
            errors.append(
                f"Cannot read label {path.name}: {error}"
            )

    if not images:
        errors.append("No images found.")

    if not labels:
        errors.append("No labels found.")

    if missing_labels:
        errors.append(
            f"Missing labels: {len(missing_labels)}"
        )

    if orphan_labels:
        errors.append(
            f"Orphan labels: {len(orphan_labels)}"
        )

    if empty_images:
        errors.append(
            f"Empty images: {len(empty_images)}"
        )

    if empty_labels:
        errors.append(
            f"Empty labels: {len(empty_labels)}"
        )

    if expected_images is None:
        errors.append(
            "Expected image count is unavailable."
        )

    elif len(images) != expected_images:
        errors.append(
            f"Image count mismatch: "
            f"expected {expected_images}, "
            f"found {len(images)}"
        )

    return {
        "split": split,
        "expected_images": expected_images,
        "images": len(images),
        "labels": len(labels),
        "paired_files": len(image_stems & label_stems),
        "missing_labels": missing_labels,
        "orphan_labels": orphan_labels,
        "empty_images": empty_images,
        "empty_labels": empty_labels,
        "errors": errors,
        "status": "FAILED" if errors else "PASSED",
    }


def validate_dataset(dataset_name):
    dataset_root = PROCESSED_ROOT / dataset_name

    errors = []

    print(f"\nValidating {dataset_name.upper()}...")

    if not dataset_root.is_dir():
        errors.append(
            f"Missing dataset: {relative_path(dataset_root)}"
        )

    yaml_valid = validate_yaml(
        dataset_root,
        errors,
    )

    preprocessing_report = load_preprocessing_report(
        dataset_name,
        errors,
    )

    split_results = {}

    for split in SPLITS:

        expected_images = None

        if preprocessing_report is not None:
            try:
                expected_images = preprocessing_report[
                    "splits"
                ][split]["retained_images"]

                if (
                    type(expected_images) is not int
                    or expected_images <= 0
                ):
                    raise ValueError(
                        "Invalid retained image count."
                    )

            except (KeyError, TypeError, ValueError):
                expected_images = None
                errors.append(
                    f"Invalid report count for {split}."
                )

        result = validate_split(
            dataset_root,
            split,
            expected_images,
        )

        split_results[split] = result

        print(
            f"  {split:<6} | "
            f"Images: {result['images']:>5} | "
            f"Labels: {result['labels']:>5} | "
            f"{result['status']}"
        )

    total_images = sum(
        result["images"]
        for result in split_results.values()
    )

    total_labels = sum(
        result["labels"]
        for result in split_results.values()
    )

    total_pairs = sum(
        result["paired_files"]
        for result in split_results.values()
    )

    if preprocessing_report is not None:
        try:
            expected_total = preprocessing_report[
                "totals"
            ]["retained_images"]

            if (
                type(expected_total) is not int
                or expected_total <= 0
            ):
                raise ValueError(
                    "Invalid total image count."
                )

            if total_images != expected_total:
                errors.append(
                    f"Total image count mismatch: "
                    f"expected {expected_total}, "
                    f"found {total_images}"
                )

        except (KeyError, TypeError, ValueError):
            errors.append(
                "Invalid total count in preprocessing report."
            )

    passed = (
        not errors
        and all(
            result["status"] == "PASSED"
            for result in split_results.values()
        )
    )

    status = "PASSED" if passed else "FAILED"

    print(f"  YAML status: {'PASSED' if yaml_valid else 'FAILED'}")
    print(f"  Dataset status: {status}")

    for error in errors:
        print(f"  ERROR: {error}")

    for split, result in split_results.items():
        for error in result["errors"]:
            print(f"  ERROR [{split}]: {error}")

    return {
        "dataset": dataset_name,
        "directory": relative_path(dataset_root),
        "yaml_valid": yaml_valid,
        "splits": split_results,
        "totals": {
            "images": total_images,
            "labels": total_labels,
            "paired_files": total_pairs,
        },
        "errors": errors,
        "status": status,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Validate processed dataset structure."
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASETS,
        default=["dataset1", "dataset2"],
        help="Datasets to validate.",
    )

    args = parser.parse_args()

    dataset_names = list(
        dict.fromkeys(args.datasets)
    )

    print("=" * 65)
    print("M5.1 - PROCESSED DATASET STRUCTURE VALIDATION")
    print("=" * 65)

    results = {
        name: validate_dataset(name)
        for name in dataset_names
    }

    passed = all(
        result["status"] == "PASSED"
        for result in results.values()
    )

    summary = {
        "validation_stage": "M5.1",
        "validation_type": "structure",
        "datasets": results,
        "totals": {
            "datasets_validated": len(results),
            "datasets_passed": sum(
                result["status"] == "PASSED"
                for result in results.values()
            ),
            "images": sum(
                result["totals"]["images"]
                for result in results.values()
            ),
            "labels": sum(
                result["totals"]["labels"]
                for result in results.values()
            ),
            "paired_files": sum(
                result["totals"]["paired_files"]
                for result in results.values()
            ),
        },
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
        / "structure_validation_summary.json"
    )

    report_path.write_text(
        json.dumps(summary, indent=4) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    print(
        f"Datasets validated : "
        f"{summary['totals']['datasets_validated']}"
    )

    print(
        f"Datasets passed    : "
        f"{summary['totals']['datasets_passed']}"
    )

    print(
        f"Total images       : "
        f"{summary['totals']['images']}"
    )

    print(
        f"Total labels       : "
        f"{summary['totals']['labels']}"
    )

    print(
        f"Paired files       : "
        f"{summary['totals']['paired_files']}"
    )

    print(
        f"Validation status  : "
        f"{summary['validation_status']}"
    )

    print(f"\nReport saved: {relative_path(report_path)}")
    print("Dataset modified: False")

    print("=" * 65)

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
