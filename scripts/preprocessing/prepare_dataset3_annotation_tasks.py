
from pathlib import Path
from collections import Counter
from tempfile import TemporaryDirectory
import hashlib
import json
import random
import shutil

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ANNOTATION_ROOT = (
    PROJECT_ROOT
    / "data"
    / "annotation"
    / "dataset3"
)

MANIFEST_PATH = (
    ANNOTATION_ROOT
    / "annotation_manifest.csv"
)

TASK_ROOT = ANNOTATION_ROOT / "tasks"

REPORT_PATH = (
    PROJECT_ROOT
    / "results"
    / "preprocessing"
    / "dataset3_annotation_tasks_summary.json"
)

RANDOM_SEED = 42

PILOT_PER_CLASS = 5

TARGET_CLASSES = {
    "Unripe": 0,
    "Ripe": 1,
}


def calculate_sha256(file_path):
    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def load_manifest():
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    manifest = pd.read_csv(MANIFEST_PATH)

    required_columns = {
        "source_file",
        "annotation_image",
        "expected_label",
        "split",
        "source_class",
        "source_class_id",
        "sha256",
        "annotation_status",
    }

    if not required_columns.issubset(
        manifest.columns
    ):
        raise ValueError(
            "Invalid annotation manifest."
        )

    if manifest.empty:
        raise ValueError(
            "Annotation manifest is empty."
        )

    if manifest["sha256"].duplicated().any():
        raise ValueError(
            "Duplicate image hashes detected."
        )

    if manifest[
        "annotation_image"
    ].duplicated().any():
        raise ValueError(
            "Duplicate image paths detected."
        )

    if set(manifest["split"]) != {
        "train", "test"
    }:
        raise ValueError(
            "Unexpected dataset splits."
        )

    for _, row in manifest.iterrows():
        class_name = row["source_class"]

        if class_name not in TARGET_CLASSES:
            raise ValueError(
                f"Unexpected class: {class_name}"
            )

        if (
            row["source_class_id"]
            != TARGET_CLASSES[class_name]
        ):
            raise ValueError(
                f"Invalid class ID: {class_name}"
            )

    return manifest


def resolve_image(relative_path):
    source = (
        ANNOTATION_ROOT / relative_path
    ).resolve()

    if not source.is_relative_to(
        ANNOTATION_ROOT.resolve()
    ):
        raise ValueError(
            f"Invalid image path: {relative_path}"
        )

    if not source.is_file():
        raise FileNotFoundError(
            f"Image not found: {source}"
        )

    return source


def create_task_assignments(manifest):
    rng = random.Random(RANDOM_SEED)

    train = manifest[
        manifest["split"] == "train"
    ].copy()

    test = manifest[
        manifest["split"] == "test"
    ].copy()

    pilot_indices = []

    for class_name in TARGET_CLASSES:
        candidates = train[
            train["source_class"] == class_name
        ].sort_values("annotation_image")

        indices = candidates.index.tolist()

        if len(indices) < PILOT_PER_CLASS:
            raise ValueError(
                f"Insufficient pilot images: "
                f"{class_name}"
            )

        pilot_indices.extend(
            rng.sample(
                indices,
                PILOT_PER_CLASS,
            )
        )

    pilot = train.loc[pilot_indices].copy()

    main_train = train.drop(
        index=pilot_indices
    ).copy()

    tasks = {
        "D3-Train-Pilot": pilot,
        "D3-Train-Main": main_train,
        "D3-Test": test,
    }

    combined = pd.concat(
        tasks.values(),
        ignore_index=True,
    )

    if len(combined) != len(manifest):
        raise RuntimeError(
            "Task image count mismatch."
        )

    if combined["sha256"].duplicated().any():
        raise RuntimeError(
            "Duplicate images across tasks."
        )

    if set(combined["sha256"]) != set(
        manifest["sha256"]
    ):
        raise RuntimeError(
            "Missing images in task assignments."
        )

    return tasks


def copy_task_images(
    task_name,
    records,
    output_root,
):
    task_directory = (
        output_root / task_name
    )

    image_directory = (
        task_directory / "images"
    )

    image_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    task_manifest = []

    records = records.sort_values(
        "annotation_image"
    )

    for _, row in records.iterrows():
        source = resolve_image(
            row["annotation_image"]
        )

        if calculate_sha256(source) != row["sha256"]:
            raise RuntimeError(
                f"Source image hash mismatch: "
                f"{source}"
            )

        destination = (
            image_directory / source.name
        )

        if destination.exists():
            raise FileExistsError(
                f"Duplicate filename: {destination}"
            )

        shutil.copy2(
            source,
            destination,
        )

        if (
            calculate_sha256(destination)
            != row["sha256"]
        ):
            raise RuntimeError(
                f"Copied image hash mismatch: "
                f"{destination}"
            )

        record = row.to_dict()

        record["task"] = task_name

        record["task_image"] = (
            f"{task_name}/images/{source.name}"
        )

        task_manifest.append(record)

    task_df = pd.DataFrame(
        task_manifest
    )

    task_df.to_csv(
        task_directory / "task_manifest.csv",
        index=False,
    )

    return task_df


def build_summary(tasks):
    distribution = {}

    for task_name, records in tasks.items():
        counts = Counter(
            records["source_class"]
        )

        distribution[task_name] = {
            "images": len(records),
            "Unripe": counts.get("Unripe", 0),
            "Ripe": counts.get("Ripe", 0),
        }

    return {
        "dataset": "dataset3",
        "random_seed": RANDOM_SEED,
        "pilot_images_per_class": (
            PILOT_PER_CLASS
        ),
        "total_images": sum(
            len(records)
            for records in tasks.values()
        ),
        "target_classes": {
            0: "Unripe",
            1: "Ripe",
        },
        "tasks": distribution,
        "original_test_split_preserved": True,
        "duplicate_images_across_tasks": 0,
        "bounding_box_annotation_status": (
            "Pending"
        ),
        "preparation_status": "Completed",
    }


def print_summary(summary):
    print("\n=== ANNOTATION TASK DISTRIBUTION ===")

    print(
        f"{'Task':<22}"
        f"{'Images':>10}"
        f"{'Unripe':>10}"
        f"{'Ripe':>10}"
    )

    for task_name, values in (
        summary["tasks"].items()
    ):
        print(
            f"{task_name:<22}"
            f"{values['images']:>10}"
            f"{values['Unripe']:>10}"
            f"{values['Ripe']:>10}"
        )

    print(
        f"\nTotal images: "
        f"{summary['total_images']}"
    )

    print(
        "Duplicate images across tasks: 0"
    )

    print("\n=== FINAL STATUS ===")
    print("Task preparation: Completed")
    print("Bounding box annotation: Pending")
    print(f"Task directory: {TASK_ROOT}")
    print(f"Summary report: {REPORT_PATH}")


def main():
    print("=" * 60)
    print("DATASET 3 - ANNOTATION TASK PREPARATION")
    print("=" * 60)

    if TASK_ROOT.exists():
        raise FileExistsError(
            f"Task directory already exists: "
            f"{TASK_ROOT}"
        )

    if REPORT_PATH.exists():
        raise FileExistsError(
            f"Report already exists: "
            f"{REPORT_PATH}"
        )

    manifest = load_manifest()

    tasks = create_task_assignments(
        manifest
    )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with TemporaryDirectory(
        dir=ANNOTATION_ROOT
    ) as temporary_directory:
        temporary_root = Path(
            temporary_directory
        )

        output_root = (
            temporary_root / "tasks"
        )

        output_root.mkdir()

        task_manifests = []

        for task_name, records in tasks.items():
            task_df = copy_task_images(
                task_name,
                records,
                output_root,
            )

            task_manifests.append(
                task_df
            )

        combined = pd.concat(
            task_manifests,
            ignore_index=True,
        )

        combined.to_csv(
            output_root
            / "annotation_tasks_manifest.csv",
            index=False,
        )

        summary = build_summary(tasks)

        temporary_report = (
            temporary_root / "summary.json"
        )

        temporary_report.write_text(
            json.dumps(
                summary,
                indent=4,
            ) + "\n",
            encoding="utf-8",
        )

        output_root.rename(TASK_ROOT)

        try:
            shutil.move(
                str(temporary_report),
                str(REPORT_PATH),
            )

        except Exception:
            shutil.rmtree(TASK_ROOT)
            raise

    print_summary(summary)


if __name__ == "__main__":
    main()
