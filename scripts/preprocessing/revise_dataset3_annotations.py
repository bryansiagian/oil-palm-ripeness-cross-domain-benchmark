
import csv
import json
import math
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from scripts.preprocessing.import_dataset3_annotations import (
    file_hash,
    extract_original_filename,
    load_class_mapping,
    remap_label,
)

from scripts.preprocessing.validate_dataset3_annotations import (
    validate_image,
    validate_label,
    draw_annotation,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ANNOTATION_ROOT = (
    PROJECT_ROOT / "data/annotation/dataset3"
)

SOURCE_ROOT = ANNOTATION_ROOT / "integrated"

EXPORT_ROOT = (
    ANNOTATION_ROOT / "exports/roboflow_test_v4"
)

OUTPUT_ROOT = ANNOTATION_ROOT / "integrated_v4"

MANIFEST_PATH = (
    SOURCE_ROOT / "integration_manifest.csv"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "results/preprocessing"
    / "dataset3_annotation_revision_v4_summary.json"
)

PREVIEW_PATH = (
    PROJECT_ROOT
    / "results/visualizations"
    / "dataset3_annotation_revision_v4"
    / "d3_test_0040.jpg"
)

TARGET_FILENAME = "d3_test_0040.jpg"

EXPECTED_VERSION = 4

EXPECTED_COUNTS = {
    "train": {
        "images": 278,
        "objects": 289,
        "Unripe": 129,
        "Ripe": 160,
    },
    "test": {
        "images": 74,
        "objects": 74,
        "Unripe": 34,
        "Ripe": 40,
    },
}

FILENAME_ALIASES = {
    "d3_train_0171.jpg": "d3_test_0044.jpg",
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

COORDINATE_TOLERANCE = 1e-8


def relative_path(path):
    return path.relative_to(
        PROJECT_ROOT
    ).as_posix()


def load_manifest():
    with MANIFEST_PATH.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        rows = list(reader)
        fields = list(reader.fieldnames or [])

    manifest = {}

    for row in rows:
        filename = row["filename"]

        if filename in manifest:
            raise ValueError(
                f"Duplicate manifest entry: {filename}"
            )

        manifest[filename] = row

    if len(manifest) != 352:
        raise ValueError(
            f"Unexpected manifest count: {len(manifest)}"
        )

    return manifest, fields


def verify_existing_dataset(manifest):
    print("\nVerifying existing integrated dataset...")

    for row in manifest.values():
        image_path = (
            SOURCE_ROOT / row["integrated_image"]
        )

        label_path = (
            SOURCE_ROOT / row["integrated_label"]
        )

        if file_hash(image_path) != (
            row["integrated_image_sha256"]
        ):
            raise ValueError(
                f"Existing image changed: {image_path.name}"
            )

        if file_hash(label_path) != (
            row["integrated_label_sha256"]
        ):
            raise ValueError(
                f"Existing label changed: {label_path.name}"
            )

    print("Existing dataset integrity: PASSED")


def load_export_config():
    with (EXPORT_ROOT / "data.yaml").open(
        encoding="utf-8"
    ) as file:
        config = yaml.safe_load(file)

    metadata = config.get("roboflow", {})

    version = int(metadata.get("version", -1))

    if version != EXPECTED_VERSION:
        raise ValueError(
            f"Expected Roboflow version "
            f"{EXPECTED_VERSION}, found {version}"
        )

    if metadata.get("project") != (
        "oil-palm-ripeness-d3-test-i7ce2"
    ):
        raise ValueError(
            "Unexpected Roboflow project"
        )

    mapping = load_class_mapping(
        EXPORT_ROOT
    )

    print(f"Roboflow version: {version}")
    print(f"Class mapping: {mapping}")

    return mapping, metadata


def parse_label_content(content):
    annotations = []

    for line in content.splitlines():
        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(
                "Invalid YOLO annotation"
            )

        annotations.append({
            "class_id": int(parts[0]),
            "bbox": tuple(map(float, parts[1:])),
        })

    return annotations


def same_coordinates(first, second):
    return all(
        math.isclose(
            a,
            b,
            rel_tol=0.0,
            abs_tol=COORDINATE_TOLERANCE,
        )
        for a, b in zip(first, second)
    )


def equivalent_annotations(first, second):
    if len(first) != len(second):
        return False

    unmatched = list(second)

    for annotation in first:
        match_index = None

        for index, candidate in enumerate(unmatched):
            if (
                annotation["class_id"]
                == candidate["class_id"]
                and same_coordinates(
                    annotation["bbox"],
                    candidate["bbox"],
                )
            ):
                match_index = index
                break

        if match_index is None:
            return False

        unmatched.pop(match_index)

    return not unmatched


def inspect_revised_export(manifest, class_mapping):
    images = sorted(
        path
        for path in EXPORT_ROOT.rglob("*")
        if path.is_file()
        and path.parent.name == "images"
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    labels = {
        path.resolve()
        for path in EXPORT_ROOT.rglob("*.txt")
        if path.is_file()
        and path.parent.name == "labels"
    }

    if len(images) != 74 or len(labels) != 74:
        raise ValueError(
            f"Expected 74 images and labels, "
            f"found {len(images)} images "
            f"and {len(labels)} labels"
        )

    expected = {
        filename
        for filename, row in manifest.items()
        if row["split"] == "test"
    }

    seen = set()
    used_labels = set()

    records = {}
    unexpected_changes = []
    bbox_corrections = []

    print("\nInspecting revised testing export...")

    for exported_image in images:
        export_filename = extract_original_filename(
            exported_image
        )

        filename = FILENAME_ALIASES.get(
            export_filename,
            export_filename,
        )

        if filename not in expected:
            raise ValueError(
                f"Unexpected test image: {filename}"
            )

        if filename in seen:
            raise ValueError(
                f"Duplicate export image: {filename}"
            )

        seen.add(filename)

        row = manifest[filename]

        exported_label = (
            exported_image.parent.parent
            / "labels"
            / f"{exported_image.stem}.txt"
        )

        if not exported_label.is_file():
            raise FileNotFoundError(exported_label)

        used_labels.add(exported_label.resolve())

        image_info = validate_image(
            exported_image
        )

        if (
            image_info["width"] != int(row["width"])
            or image_info["height"] != int(row["height"])
        ):
            raise ValueError(
                f"Revised image dimensions changed: "
                f"{filename}"
            )

        if image_info["pixel_sha256"] != (
            row["exported_pixel_sha256"]
        ):
            raise ValueError(
                f"Revised image pixels changed: {filename}. "
                "Geometry review required."
            )

        content, counts, corrections = remap_label(
            exported_label,
            class_mapping,
        )

        for correction in corrections:
            correction["filename"] = filename
            bbox_corrections.append(correction)

        old_label_path = (
            SOURCE_ROOT / row["integrated_label"]
        )

        old_annotations = validate_label(
            old_label_path
        )

        new_annotations = parse_label_content(
            content
        )

        changed = not equivalent_annotations(
            old_annotations,
            new_annotations,
        )

        if filename == TARGET_FILENAME:
            if (
                len(old_annotations) != 1
                or len(new_annotations) != 1
            ):
                raise ValueError(
                    "Unexpected target object count"
                )

            if old_annotations[0]["class_id"] != 0:
                raise ValueError(
                    "Original target class is not Unripe"
                )

            if new_annotations[0]["class_id"] != 1:
                raise ValueError(
                    "Revised target class is not Ripe"
                )

            if same_coordinates(
                old_annotations[0]["bbox"],
                new_annotations[0]["bbox"],
            ):
                raise ValueError(
                    "Target bounding box was not changed"
                )

            print(f"\n[CORRECTED] {filename}")
            print("Class: Unripe -> Ripe")
            print(
                "Old bbox:",
                old_annotations[0]["bbox"],
            )
            print(
                "New bbox:",
                new_annotations[0]["bbox"],
            )

        elif changed:
            unexpected_changes.append(filename)

        records[filename] = {
            "export_filename": export_filename,
            "exported_image": exported_image,
            "exported_label": exported_label,
            "exported_image_sha256":
                file_hash(exported_image),
            "exported_label_sha256":
                file_hash(exported_label),
            "label_content": content,
            "object_count": sum(counts.values()),
            "changed": changed,
            "old_annotations": old_annotations,
            "new_annotations": new_annotations,
        }

    if seen != expected:
        raise ValueError(
            f"Missing test images: "
            f"{sorted(expected - seen)}"
        )

    if labels != used_labels:
        raise ValueError(
            "Orphan export labels detected"
        )

    if unexpected_changes:
        raise ValueError(
            "Unexpected annotation changes: "
            f"{unexpected_changes}"
        )

    if not records[TARGET_FILENAME]["changed"]:
        raise ValueError(
            "Target annotation was not revised"
        )

    print("\nTest image identity checks: PASSED")
    print("Unexpected annotation changes: 0")
    print("Planned annotation changes: 1")

    return records, bbox_corrections


def apply_revision(
    output_root,
    manifest,
    fields,
    records,
):
    shutil.copytree(
        SOURCE_ROOT,
        output_root,
    )

    for filename, record in records.items():
        row = manifest[filename]

        image_destination = (
            output_root / row["integrated_image"]
        )

        label_destination = (
            output_root / row["integrated_label"]
        )

        if file_hash(record["exported_image"]) != (
            record["exported_image_sha256"]
        ):
            raise ValueError(
                f"Export image changed during revision: "
                f"{filename}"
            )

        if file_hash(record["exported_label"]) != (
            record["exported_label_sha256"]
        ):
            raise ValueError(
                f"Export label changed during revision: "
                f"{filename}"
            )

        shutil.copy2(
            record["exported_image"],
            image_destination,
        )

        label_destination.write_text(
            record["label_content"],
            encoding="utf-8",
        )

        row["exported_image"] = relative_path(
            record["exported_image"]
        )

        row["exported_label"] = relative_path(
            record["exported_label"]
        )

        row["exported_image_sha256"] = (
            record["exported_image_sha256"]
        )

        row["exported_label_sha256"] = (
            record["exported_label_sha256"]
        )

        row["integrated_image_sha256"] = file_hash(
            image_destination
        )

        row["integrated_label_sha256"] = file_hash(
            label_destination
        )

        row["object_count"] = str(
            record["object_count"]
        )

    with (
        output_root / "integration_manifest.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(manifest.values())


def validate_revised_dataset(
    output_root,
    manifest,
):
    summaries = {}
    seen_file_hashes = set()
    seen_pixel_hashes = set()
    seen_original_pixel_hashes = set()

    target_record = None

    for split in ("train", "test"):
        print(f"\nValidating revised {split} split...")

        rows = [
            row
            for row in manifest.values()
            if row["split"] == split
        ]

        expected_images = {
            (
                output_root
                / row["integrated_image"]
            ).resolve()
            for row in rows
        }

        expected_labels = {
            (
                output_root
                / row["integrated_label"]
            ).resolve()
            for row in rows
        }

        actual_images = {
            path.resolve()
            for path in (
                output_root / split / "images"
            ).iterdir()
            if path.is_file()
            and path.suffix.lower()
            in IMAGE_EXTENSIONS
        }

        actual_labels = {
            path.resolve()
            for path in (
                output_root / split / "labels"
            ).glob("*.txt")
        }

        if actual_images != expected_images:
            raise ValueError(
                f"{split}: Image coverage mismatch"
            )

        if actual_labels != expected_labels:
            raise ValueError(
                f"{split}: Label coverage mismatch"
            )

        object_counts = Counter()
        source_counts = Counter()

        mismatches = []

        for row in rows:
            image_path = (
                output_root / row["integrated_image"]
            )

            label_path = (
                output_root / row["integrated_label"]
            )

            info = validate_image(
                image_path
            )

            annotations = validate_label(
                label_path
            )

            image_digest = file_hash(image_path)
            label_digest = file_hash(label_path)

            if image_digest != (
                row["integrated_image_sha256"]
            ):
                raise ValueError(
                    f"Image integrity failed: {image_path}"
                )

            if label_digest != (
                row["integrated_label_sha256"]
            ):
                raise ValueError(
                    f"Label integrity failed: {label_path}"
                )

            if info["pixel_sha256"] != (
                row["exported_pixel_sha256"]
            ):
                raise ValueError(
                    f"Pixel integrity failed: {image_path}"
                )

            if (
                info["width"] != int(row["width"])
                or info["height"] != int(row["height"])
            ):
                raise ValueError(
                    f"Dimension mismatch: {image_path}"
                )

            if len(annotations) != int(
                row["object_count"]
            ):
                raise ValueError(
                    f"Object count mismatch: {label_path}"
                )

            if image_digest in seen_file_hashes:
                raise ValueError(
                    f"Duplicate image file: {image_path}"
                )

            seen_file_hashes.add(image_digest)

            pixel_digest = info["pixel_sha256"]

            if pixel_digest in seen_pixel_hashes:
                raise ValueError(
                    f"Duplicate image pixels: {image_path}"
                )

            seen_pixel_hashes.add(pixel_digest)

            original_digest = (
                row["original_pixel_sha256"]
            )

            if original_digest in seen_original_pixel_hashes:
                raise ValueError(
                    f"Duplicate original pixels: "
                    f"{image_path}"
                )

            seen_original_pixel_hashes.add(
                original_digest
            )

            annotated_classes = {
                item["class_name"]
                for item in annotations
            }

            if annotated_classes != {
                row["source_class"]
            }:
                mismatches.append(row["filename"])

            object_counts.update(
                item["class_name"]
                for item in annotations
            )

            source_counts[row["source_class"]] += 1

            if row["filename"] == TARGET_FILENAME:
                target_record = {
                    "filename": row["filename"],
                    "image_path": image_path,
                    "source_class": row["source_class"],
                    "annotations": annotations,
                    "requires_class_review": False,
                }

        expected = EXPECTED_COUNTS[split]

        if len(rows) != expected["images"]:
            raise ValueError(
                f"{split}: Unexpected image count"
            )

        if sum(object_counts.values()) != (
            expected["objects"]
        ):
            raise ValueError(
                f"{split}: Unexpected object count"
            )

        for name in ("Unripe", "Ripe"):
            if object_counts[name] != expected[name]:
                raise ValueError(
                    f"{split}: Unexpected {name} count"
                )

        if mismatches:
            raise ValueError(
                f"{split}: Class mismatches remain: "
                f"{mismatches}"
            )

        summaries[split] = {
            "images": len(rows),
            "labels": len(actual_labels),
            "objects": sum(object_counts.values()),
            "source_class_distribution":
                dict(source_counts),
            "object_class_distribution":
                dict(object_counts),
            "class_mismatch_images": len(mismatches),
            "technical_validation_status": "PASSED",
        }

        print(f"Images: {len(rows)}")
        print(f"Objects: {sum(object_counts.values())}")
        print(f"Object distribution: {dict(object_counts)}")
        print("Class mismatches: 0")
        print("Technical validation: PASSED")

    if target_record is None:
        raise ValueError(
            "Corrected annotation not found"
        )

    return summaries, target_record


def main():
    print("=" * 60)
    print("DATASET 3 ANNOTATION REVISION V4")
    print("=" * 60)

    for path in (
        OUTPUT_ROOT,
        REPORT_PATH,
        PREVIEW_PATH,
    ):
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    manifest, fields = load_manifest()

    verify_existing_dataset(manifest)

    class_mapping, metadata = load_export_config()

    records, bbox_corrections = (
        inspect_revised_export(
            manifest,
            class_mapping,
        )
    )

    created_outputs = []

    try:
        with TemporaryDirectory(
            prefix="dataset3_revision_",
            dir=ANNOTATION_ROOT,
        ) as temporary:
            temporary_root = Path(temporary)

            staged_output = (
                temporary_root / "integrated_v4"
            )

            staged_preview = (
                temporary_root / TARGET_FILENAME
            )

            apply_revision(
                staged_output,
                manifest,
                fields,
                records,
            )

            summaries, target_record = (
                validate_revised_dataset(
                    staged_output,
                    manifest,
                )
            )

            draw_annotation(
                target_record,
                staged_preview,
            )

            target = records[TARGET_FILENAME]

            report = {
                "dataset": "dataset3",
                "stage": "M4.6.5",
                "revision": "v4",
                "previous_dataset": relative_path(
                    SOURCE_ROOT
                ),
                "revised_dataset": relative_path(
                    OUTPUT_ROOT
                ),
                "roboflow_export": relative_path(
                    EXPORT_ROOT
                ),
                "roboflow_metadata": metadata,
                "class_mapping": class_mapping,
                "correction": {
                    "filename": TARGET_FILENAME,
                    "split": "test",
                    "previous_class": "Unripe",
                    "revised_class": "Ripe",
                    "previous_class_id": 0,
                    "revised_class_id": 1,
                    "previous_bbox": list(
                        target["old_annotations"][0]["bbox"]
                    ),
                    "revised_bbox": list(
                        target["new_annotations"][0]["bbox"]
                    ),
                    "reason": (
                        "Manual annotation quality review: "
                        "class correction and bounding box "
                        "adjustment."
                    ),
                },
                "splits": summaries,
                "totals": {
                    "images": 352,
                    "labels": 352,
                    "objects": 363,
                    "object_class_distribution": {
                        "Unripe": 163,
                        "Ripe": 200,
                    },
                    "corrected_images": 1,
                    "unexpected_annotation_changes": 0,
                    "class_mismatch_images": 0,
                    "exact_file_duplicate_groups": 0,
                    "pixel_duplicate_groups": 0,
                    "revised_test_images_verified": 74,
                },
                "test_export_bbox_corrections":
                    bbox_corrections,
                "training_annotations_modified": False,
                "previous_dataset_modified": False,
                "raw_data_modified": False,
                "export_data_modified": False,
                "original_test_split_preserved": True,
                "technical_validation_status": "PASSED",
                "visual_annotation_review_status":
                    "PENDING",
                "near_duplicate_validation_status":
                    "PENDING",
                "revision_status": "COMPLETED",
                "overall_validation_status":
                    "REVIEW_REQUIRED",
            }

            staged_output.rename(OUTPUT_ROOT)
            created_outputs.append(OUTPUT_ROOT)

            PREVIEW_PATH.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            shutil.copy2(
                staged_preview,
                PREVIEW_PATH,
            )

            created_outputs.append(PREVIEW_PATH)

            REPORT_PATH.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with REPORT_PATH.open(
                "x",
                encoding="utf-8",
            ) as file:
                created_outputs.append(REPORT_PATH)

                json.dump(
                    report,
                    file,
                    indent=4,
                )

                file.write("\n")

    except Exception:
        for path in reversed(created_outputs):
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()

        raise

    print("\n" + "=" * 60)
    print("ANNOTATION REVISION COMPLETED")
    print("=" * 60)

    print("Total images: 352")
    print("Total labels: 352")
    print("Total objects: 363")
    print("Unripe objects: 163")
    print("Ripe objects: 200")
    print("Corrected images: 1")
    print("Unexpected annotation changes: 0")
    print("Class mismatches: 0")
    print("Exact file duplicate groups: 0")
    print("Pixel duplicate groups: 0")
    print("Technical validation: PASSED")
    print("Visual annotation review: PENDING")
    print("Previous dataset modified: False")

    print(
        f"\nOutput: {relative_path(OUTPUT_ROOT)}"
    )

    print(
        f"Report: {relative_path(REPORT_PATH)}"
    )

    print(
        f"Preview: {relative_path(PREVIEW_PATH)}"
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
