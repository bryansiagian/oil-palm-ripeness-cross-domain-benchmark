
import csv
import hashlib
import json
import math
import re
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import imagehash
import yaml
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ANNOTATION_ROOT = PROJECT_ROOT / "data/annotation/dataset3"
EXPORT_ROOT = ANNOTATION_ROOT / "exports"
INTEGRATED_ROOT = ANNOTATION_ROOT / "integrated"

MANIFEST_PATH = ANNOTATION_ROOT / "annotation_manifest.csv"

REPORT_PATH = (
    PROJECT_ROOT
    / "results/preprocessing"
    / "dataset3_annotation_integration_summary.json"
)

TARGET_CLASSES = {
    "Unripe": 0,
    "Ripe": 1,
}

SPLITS = ("train", "test")

EXPECTED_EXPORT_COUNTS = {
    "train": 279,
    "test": 74,
}

EXPECTED_INTEGRATED_COUNTS = {
    "train": 278,
    "test": 74,
}

EXCLUSIONS = {
    "d3_train_0189.jpg": {
        "retained_image": "d3_train_0172.jpg",
        "reason": "Confirmed same-split pixel-level duplicate",
        "duplicate_type": "same_split",
    },
    "d3_train_0171.jpg": {
        "retained_image": "d3_test_0044.jpg",
        "reason": "Confirmed cross-split pixel-level duplicate",
        "duplicate_type": "cross_split",
    },
}

FILENAME_ALIASES = {
    "test": {
        "d3_train_0171.jpg": "d3_test_0044.jpg",
    }
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

MAX_CLIPPING_OVERFLOW = 0.0001
BBOX_TOLERANCE = 1e-6
MAX_TRANSFORMATION_DISTANCE = 2

ORIENTATION_OPERATIONS = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}

TRANSFORMS = {
    "identity": None,
    "rotate_90": Image.Transpose.ROTATE_90,
    "rotate_180": Image.Transpose.ROTATE_180,
    "rotate_270": Image.Transpose.ROTATE_270,
    "flip_horizontal": Image.Transpose.FLIP_LEFT_RIGHT,
    "flip_vertical": Image.Transpose.FLIP_TOP_BOTTOM,
    "transpose": Image.Transpose.TRANSPOSE,
    "transverse": Image.Transpose.TRANSVERSE,
}


def relative_path(path):
    return path.relative_to(PROJECT_ROOT).as_posix()


def file_hash(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def pixel_hash(image):
    digest = hashlib.sha256()

    digest.update(
        f"{image.width}x{image.height}:RGB:".encode()
    )

    digest.update(image.tobytes())

    return digest.hexdigest()


def load_image(path, apply_orientation=True):
    with Image.open(path) as image:
        orientation = image.getexif().get(274, 1)

        if apply_orientation:
            operation = ORIENTATION_OPERATIONS.get(
                orientation
            )

            if operation is not None:
                image = image.transpose(operation)

        image = image.convert("RGB")

        if image.width <= 0 or image.height <= 0:
            raise ValueError(
                f"Invalid image dimensions: {path}"
            )

        return image, orientation


def load_manifest():
    with MANIFEST_PATH.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    manifest = {}

    for row in rows:
        filename = Path(
            row["annotation_image"]
        ).name

        if filename in manifest:
            raise ValueError(
                f"Duplicate manifest entry: {filename}"
            )

        if row["split"] not in SPLITS:
            raise ValueError(
                f"Invalid manifest split: {filename}"
            )

        if row["source_class"] not in TARGET_CLASSES:
            raise ValueError(
                f"Invalid source class: {filename}"
            )

        manifest[filename] = row

    if len(manifest) != 354:
        raise ValueError(
            f"Expected 354 manifest entries, "
            f"found {len(manifest)}"
        )

    return manifest


def verify_original_image(row):
    path = (
        ANNOTATION_ROOT
        / row["annotation_image"]
    )

    if not path.is_file():
        raise FileNotFoundError(path)

    if file_hash(path) != row["sha256"]:
        raise ValueError(
            f"Original image changed: {path.name}"
        )

    return path


def verify_exclusions(manifest):
    for excluded, details in EXCLUSIONS.items():
        retained = details["retained_image"]

        excluded_row = manifest[excluded]
        retained_row = manifest[retained]

        if (
            excluded_row["source_class"]
            != retained_row["source_class"]
        ):
            raise ValueError(
                f"Conflicting duplicate classes: {excluded}"
            )

        first_path = verify_original_image(
            excluded_row
        )

        second_path = verify_original_image(
            retained_row
        )

        first, _ = load_image(first_path)
        second, _ = load_image(second_path)

        if (
            first.size != second.size
            or pixel_hash(first) != pixel_hash(second)
        ):
            raise ValueError(
                f"Duplicate verification failed: {excluded}"
            )

        same_split = (
            excluded_row["split"]
            == retained_row["split"]
        )

        expected_same_split = (
            details["duplicate_type"] == "same_split"
        )

        if same_split != expected_same_split:
            raise ValueError(
                f"Unexpected duplicate relationship: "
                f"{excluded}"
            )

        if not same_split:
            if (
                excluded_row["split"] != "train"
                or retained_row["split"] != "test"
            ):
                raise ValueError(
                    "Cross-split exclusion must preserve test"
                )

        print(
            f"[EXCLUDED] {excluded} -> "
            f"retained {retained} "
            f"({details['duplicate_type']})"
        )


def load_class_mapping(export_directory):
    with (export_directory / "data.yaml").open(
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
        config.get("nc") != 2
        or set(names) != {0, 1}
        or set(names.values()) != set(TARGET_CLASSES)
    ):
        raise ValueError(
            f"Unexpected export classes: {names}"
        )

    return {
        source_id: TARGET_CLASSES[name]
        for source_id, name in names.items()
    }


def extract_original_filename(path):
    matches = re.findall(
        r"d3_(?:train|test)_\d{4}",
        path.name,
        flags=re.IGNORECASE,
    )

    if len(matches) != 1:
        raise ValueError(
            f"Cannot identify original filename: {path.name}"
        )

    return matches[0].lower() + ".jpg"


def verify_transformation(original_path, exported_path):
    original, original_orientation = load_image(
        original_path
    )

    exported, exported_orientation = load_image(
        exported_path,
        apply_orientation=False,
    )

    if exported_orientation not in (None, 1):
        raise ValueError(
            f"Export contains non-neutral EXIF orientation: "
            f"{exported_path.name}. "
            "Manual geometry review required."
        )

    exported_phash = imagehash.phash(exported)

    candidates = []

    for name, operation in TRANSFORMS.items():
        transformed = (
            original
            if operation is None
            else original.transpose(operation)
        )

        if transformed.size != exported.size:
            continue

        distance = int(
            imagehash.phash(transformed)
            - exported_phash
        )

        candidates.append((distance, name))

    if not candidates:
        raise ValueError(
            f"No matching dimensions: {exported_path.name}"
        )

    candidates.sort()

    distance, transformation = candidates[0]

    if distance > MAX_TRANSFORMATION_DISTANCE:
        raise ValueError(
            f"Image similarity check failed: "
            f"{exported_path.name}, distance={distance}"
        )

    if (
        len(candidates) > 1
        and candidates[1][0] == distance
    ):
        raise ValueError(
            f"Ambiguous transformation: {exported_path.name}"
        )

    operation = TRANSFORMS[transformation]

    transformed = (
        original
        if operation is None
        else original.transpose(operation)
    )

    return {
        "transformation": transformation,
        "hamming_distance": distance,
        "original_size": list(original.size),
        "exported_size": list(exported.size),
        "original_exif_orientation": original_orientation,
        "exported_exif_orientation": exported_orientation,
        "transformed_pixel_match": (
            pixel_hash(transformed) == pixel_hash(exported)
        ),
        "exported_pixel_sha256": pixel_hash(exported),
        "original_pixel_sha256": pixel_hash(original),
    }


def bbox_to_corners(coordinates):
    x, y, width, height = coordinates

    return (
        x - width / 2,
        y - height / 2,
        x + width / 2,
        y + height / 2,
    )


def corners_to_bbox(corners):
    xmin, ymin, xmax, ymax = corners

    return (
        (xmin + xmax) / 2,
        (ymin + ymax) / 2,
        xmax - xmin,
        ymax - ymin,
    )


def calculate_overflow(corners):
    xmin, ymin, xmax, ymax = corners

    return max(
        0.0,
        -xmin,
        -ymin,
        xmax - 1.0,
        ymax - 1.0,
    )


def validate_and_clip_bbox(
    coordinates,
    label_path,
    line_number,
):
    context = f"{label_path}:{line_number}"

    if not all(
        math.isfinite(value)
        for value in coordinates
    ):
        raise ValueError(
            f"{context}: Non-finite coordinates"
        )

    if not all(
        0 <= value <= 1
        for value in coordinates
    ):
        raise ValueError(
            f"{context}: Invalid normalized coordinates"
        )

    if coordinates[2] <= 0 or coordinates[3] <= 0:
        raise ValueError(
            f"{context}: Invalid bounding box size"
        )

    corners = bbox_to_corners(coordinates)
    overflow = calculate_overflow(corners)

    if overflow <= BBOX_TOLERANCE:
        return coordinates, None

    if overflow > MAX_CLIPPING_OVERFLOW:
        raise ValueError(
            f"{context}: Overflow {overflow:.10f} "
            "exceeds clipping threshold"
        )

    xmin, ymin, xmax, ymax = corners

    clipped_corners = (
        max(0.0, xmin),
        max(0.0, ymin),
        min(1.0, xmax),
        min(1.0, ymax),
    )

    clipped_bbox = corners_to_bbox(
        clipped_corners
    )

    if clipped_bbox[2] <= 0 or clipped_bbox[3] <= 0:
        raise ValueError(
            f"{context}: Degenerate clipped bounding box"
        )

    if calculate_overflow(
        bbox_to_corners(clipped_bbox)
    ) > BBOX_TOLERANCE:
        raise ValueError(
            f"{context}: Bounding box clipping failed"
        )

    correction = {
        "label_file": relative_path(label_path),
        "line_number": line_number,
        "original_bbox": list(coordinates),
        "corrected_bbox": list(clipped_bbox),
        "original_corners": list(corners),
        "corrected_corners": list(clipped_corners),
        "overflow": overflow,
        "correction_type": "boundary_clipping",
    }

    return clipped_bbox, correction


def remap_label(label_path, class_mapping):
    lines = []
    counts = Counter()
    corrections = []
    seen_boxes = set()

    content = label_path.read_text(
        encoding="utf-8-sig"
    )

    for line_number, line in enumerate(
        content.splitlines(),
        start=1,
    ):
        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(
                f"{label_path}:{line_number}: "
                "Expected five YOLO fields"
            )

        source_id = int(parts[0])

        if source_id not in class_mapping:
            raise ValueError(
                f"{label_path}:{line_number}: "
                f"Unknown class ID {source_id}"
            )

        coordinates = tuple(
            map(float, parts[1:])
        )

        corrected_bbox, correction = (
            validate_and_clip_bbox(
                coordinates,
                label_path,
                line_number,
            )
        )

        target_id = class_mapping[source_id]

        if correction is not None:
            coordinate_text = " ".join(
                f"{value:.12f}"
                for value in corrected_bbox
            )

            correction["source_class_id"] = source_id
            correction["target_class_id"] = target_id

            corrections.append(correction)

        else:
            coordinate_text = " ".join(parts[1:])

        serialized = tuple(
            map(float, coordinate_text.split())
        )

        if (
            serialized[2] <= 0
            or serialized[3] <= 0
            or calculate_overflow(
                bbox_to_corners(serialized)
            ) > BBOX_TOLERANCE
        ):
            raise ValueError(
                f"Invalid serialized bounding box: {label_path}"
            )

        box_key = (target_id, *serialized)

        if box_key in seen_boxes:
            raise ValueError(
                f"Duplicate bounding box: {label_path}"
            )

        seen_boxes.add(box_key)

        lines.append(
            f"{target_id} {coordinate_text}"
        )

        counts[target_id] += 1

    if not lines:
        raise ValueError(
            f"Empty annotation: {label_path}"
        )

    return (
        "\n".join(lines) + "\n",
        counts,
        corrections,
    )


def inspect_export(split, manifest):
    export_directory = (
        EXPORT_ROOT / f"roboflow_{split}"
    )

    class_mapping = load_class_mapping(
        export_directory
    )

    images = sorted(
        path
        for path in export_directory.rglob("*")
        if path.is_file()
        and path.parent.name == "images"
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    labels = {
        path.resolve()
        for path in export_directory.rglob("*.txt")
        if path.parent.name == "labels"
    }

    if len(images) != EXPECTED_EXPORT_COUNTS[split]:
        raise ValueError(
            f"{split}: unexpected export count "
            f"{len(images)}"
        )

    expected = {
        filename
        for filename, row in manifest.items()
        if row["split"] == split
        and filename not in EXCLUSIONS
    }

    if len(expected) != EXPECTED_INTEGRATED_COUNTS[split]:
        raise ValueError(
            f"{split}: unexpected manifest count"
        )

    seen = set()
    used_labels = set()

    records = []
    skipped_exports = []
    bbox_corrections = []

    source_counts = Counter()
    object_counts = Counter()
    transformation_counts = Counter()
    distance_counts = Counter()

    exported_objects = 0
    excluded_objects = 0

    print(f"\nInspecting {split} export...")
    print(f"Class mapping: {class_mapping}")

    for exported_image in images:
        export_filename = extract_original_filename(
            exported_image
        )

        filename = FILENAME_ALIASES.get(
            split, {}
        ).get(
            export_filename,
            export_filename,
        )

        exported_label = (
            exported_image.parent.parent
            / "labels"
            / f"{exported_image.stem}.txt"
        )

        if not exported_label.is_file():
            raise FileNotFoundError(exported_label)

        used_labels.add(
            exported_label.resolve()
        )

        content, counts, corrections = remap_label(
            exported_label,
            class_mapping,
        )

        exported_objects += sum(counts.values())

        if filename not in manifest:
            raise ValueError(
                f"Unknown image: {filename}"
            )

        row = manifest[filename]

        if row["split"] != split:
            raise ValueError(
                f"Unexpected split: {filename}"
            )

        original_image = verify_original_image(
            row
        )

        transformation = verify_transformation(
            original_image,
            exported_image,
        )

        if filename in EXCLUSIONS:
            excluded_objects += sum(counts.values())

            skipped_exports.append({
                "image": filename,
                "exported_image": relative_path(
                    exported_image
                ),
                "excluded_objects": sum(counts.values()),
                "reason": EXCLUSIONS[filename]["reason"],
                "transformation": transformation,
            })

            print(
                f"[SKIPPED EXPORT] {filename}"
            )

            continue

        if filename not in expected:
            raise ValueError(
                f"Unexpected exported image: {filename}"
            )

        if filename in seen:
            raise ValueError(
                f"Repeated exported image: {filename}"
            )

        seen.add(filename)

        if filename != export_filename:
            print(
                f"[ALIAS] {export_filename} -> {filename}"
            )

        for correction in corrections:
            correction["image"] = filename
            correction["split"] = split

            bbox_corrections.append(correction)

            print(
                f"[CLIPPED] {filename} | "
                f"overflow: "
                f"{correction['overflow']:.10f}"
            )

        source_counts[row["source_class"]] += 1
        object_counts.update(counts)

        transformation_counts[
            transformation["transformation"]
        ] += 1

        distance_counts[
            transformation["hamming_distance"]
        ] += 1

        records.append({
            "filename": filename,
            "split": split,
            "source_class": row["source_class"],
            "source_file": row["source_file"],
            "original_image": original_image,
            "original_sha256": row["sha256"],
            "exported_image": exported_image,
            "exported_label": exported_label,
            "exported_image_sha256": file_hash(
                exported_image
            ),
            "exported_label_sha256": file_hash(
                exported_label
            ),
            "label_content": content,
            "object_count": sum(counts.values()),
            "transformation": transformation,
        })

    missing = expected - seen

    if missing:
        raise ValueError(
            f"Missing images: {sorted(missing)}"
        )

    if labels != used_labels:
        raise ValueError(
            f"{split}: orphan or unexpected labels"
        )

    expected_skipped = (
        {"d3_train_0171.jpg"}
        if split == "train"
        else set()
    )

    if {
        item["image"]
        for item in skipped_exports
    } != expected_skipped:
        raise ValueError(
            f"{split}: unexpected skipped exports"
        )

    if exported_objects != (
        sum(object_counts.values())
        + excluded_objects
    ):
        raise ValueError(
            f"{split}: object accounting mismatch"
        )

    summary = {
        "exported_images": len(images),
        "integrated_images": len(records),
        "integrated_labels": len(records),
        "exported_objects": exported_objects,
        "integrated_objects": sum(object_counts.values()),
        "excluded_objects": excluded_objects,
        "source_class_distribution": {
            name: source_counts[name]
            for name in TARGET_CLASSES
        },
        "object_class_distribution": {
            name: object_counts[class_id]
            for name, class_id in TARGET_CLASSES.items()
        },
        "class_mapping": class_mapping,
        "transformation_distribution": dict(
            transformation_counts
        ),
        "hamming_distance_distribution": dict(
            distance_counts
        ),
        "clipped_bounding_boxes": len(bbox_corrections),
        "bbox_corrections": bbox_corrections,
        "skipped_exports": skipped_exports,
    }

    return records, summary


def verify_integrated_uniqueness(records):
    original_hashes = {}
    exported_hashes = {}

    for record in records:
        filename = record["filename"]
        transformation = record["transformation"]

        for index, digest in (
            (
                original_hashes,
                transformation["original_pixel_sha256"],
            ),
            (
                exported_hashes,
                transformation["exported_pixel_sha256"],
            ),
        ):
            if digest in index:
                raise ValueError(
                    f"Remaining pixel-level duplicate: "
                    f"{index[digest]} and {filename}"
                )

            index[digest] = filename

    return {
        "unique_original_pixel_hashes": len(
            original_hashes
        ),
        "unique_exported_pixel_hashes": len(
            exported_hashes
        ),
        "remaining_pixel_duplicate_groups": 0,
    }


def write_integrated_dataset(output_root, records):
    manifest_rows = []

    for split in SPLITS:
        for folder in ("images", "labels"):
            (
                output_root / split / folder
            ).mkdir(
                parents=True,
                exist_ok=True,
            )

    for record in records:
        split = record["split"]
        filename = record["filename"]

        exported_image = record["exported_image"]
        exported_label = record["exported_label"]

        if file_hash(exported_image) != (
            record["exported_image_sha256"]
        ):
            raise ValueError(
                f"Export image changed: {filename}"
            )

        if file_hash(exported_label) != (
            record["exported_label_sha256"]
        ):
            raise ValueError(
                f"Export label changed: {filename}"
            )

        image_name = (
            Path(filename).stem
            + exported_image.suffix.lower()
        )

        image_relative = (
            Path(split) / "images" / image_name
        )

        label_relative = (
            Path(split)
            / "labels"
            / f"{Path(filename).stem}.txt"
        )

        image_destination = (
            output_root / image_relative
        )

        label_destination = (
            output_root / label_relative
        )

        shutil.copy2(
            exported_image,
            image_destination,
        )

        label_destination.write_text(
            record["label_content"],
            encoding="utf-8",
        )

        if file_hash(image_destination) != (
            record["exported_image_sha256"]
        ):
            raise ValueError(
                f"Copied image hash mismatch: {filename}"
            )

        transformation = record["transformation"]

        manifest_rows.append({
            "filename": filename,
            "split": split,
            "source_class": record["source_class"],
            "source_file": record["source_file"],
            "original_image": relative_path(
                record["original_image"]
            ),
            "original_sha256": record["original_sha256"],
            "original_pixel_sha256":
                transformation["original_pixel_sha256"],
            "exported_image": relative_path(
                exported_image
            ),
            "exported_label": relative_path(
                exported_label
            ),
            "exported_image_sha256":
                record["exported_image_sha256"],
            "exported_label_sha256":
                record["exported_label_sha256"],
            "integrated_image": image_relative.as_posix(),
            "integrated_label": label_relative.as_posix(),
            "integrated_image_sha256": file_hash(
                image_destination
            ),
            "integrated_label_sha256": file_hash(
                label_destination
            ),
            "exported_pixel_sha256":
                transformation["exported_pixel_sha256"],
            "transformation":
                transformation["transformation"],
            "hamming_distance":
                transformation["hamming_distance"],
            "transformed_pixel_match":
                transformation["transformed_pixel_match"],
            "original_exif_orientation":
                transformation["original_exif_orientation"],
            "exported_exif_orientation":
                transformation["exported_exif_orientation"],
            "width": transformation["exported_size"][0],
            "height": transformation["exported_size"][1],
            "object_count": record["object_count"],
            "annotation_status": "integrated",
        })

    manifest_destination = (
        output_root / "integration_manifest.csv"
    )

    with manifest_destination.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(manifest_rows[0]),
        )

        writer.writeheader()
        writer.writerows(manifest_rows)

    (output_root / "classes.txt").write_text(
        "Unripe\nRipe\n",
        encoding="utf-8",
    )

    return len(manifest_rows)


def main():
    print("=" * 60)
    print("DATASET 3 ANNOTATION INTEGRATION")
    print("=" * 60)

    if INTEGRATED_ROOT.exists():
        raise FileExistsError(
            f"Integrated directory already exists: "
            f"{INTEGRATED_ROOT}"
        )

    if REPORT_PATH.exists():
        raise FileExistsError(
            f"Integration report already exists: {REPORT_PATH}"
        )

    manifest = load_manifest()

    verify_exclusions(manifest)

    records = []
    split_reports = {}

    for split in SPLITS:
        split_records, summary = inspect_export(
            split,
            manifest,
        )

        records.extend(split_records)
        split_reports[split] = summary

    uniqueness = verify_integrated_uniqueness(
        records
    )

    if len(records) != 352:
        raise ValueError(
            f"Expected 352 integrated images, "
            f"found {len(records)}"
        )

    total_exported_objects = sum(
        summary["exported_objects"]
        for summary in split_reports.values()
    )

    total_integrated_objects = sum(
        summary["integrated_objects"]
        for summary in split_reports.values()
    )

    total_excluded_objects = sum(
        summary["excluded_objects"]
        for summary in split_reports.values()
    )

    total_clipped_boxes = sum(
        summary["clipped_bounding_boxes"]
        for summary in split_reports.values()
    )

    if total_exported_objects != 364:
        raise ValueError(
            f"Expected 364 exported objects, "
            f"found {total_exported_objects}"
        )

    if total_clipped_boxes != 8:
        raise ValueError(
            f"Expected 8 retained clipping corrections, "
            f"found {total_clipped_boxes}"
        )

    report = {
        "dataset": "dataset3",
        "stage": "M4.5.9",
        "source": relative_path(EXPORT_ROOT),
        "destination": relative_path(INTEGRATED_ROOT),
        "image_source_policy": "roboflow_export",
        "original_manifest_images": len(manifest),
        "excluded_images": EXCLUSIONS,
        "filename_aliases": FILENAME_ALIASES,
        "target_classes": TARGET_CLASSES,
        "bounding_box_policy": {
            "numerical_tolerance": BBOX_TOLERANCE,
            "maximum_clipping_overflow":
                MAX_CLIPPING_OVERFLOW,
            "correction_method": "boundary_clipping",
        },
        "transformation_policy": {
            "maximum_hamming_distance":
                MAX_TRANSFORMATION_DISTANCE,
            "matching_dimensions_required": True,
            "unique_best_transform_required": True,
            "neutral_export_exif_required": True,
            "bounding_box_rotation_applied": False,
            "export_image_bytes_preserved": True,
        },
        "splits": split_reports,
        "totals": {
            "exported_images": sum(
                EXPECTED_EXPORT_COUNTS.values()
            ),
            "integrated_images": len(records),
            "integrated_labels": len(records),
            "exported_objects": total_exported_objects,
            "integrated_objects": total_integrated_objects,
            "excluded_objects": total_excluded_objects,
            "excluded_original_images": len(EXCLUSIONS),
            "clipped_bounding_boxes": total_clipped_boxes,
            **uniqueness,
        },
        "original_test_split_preserved": True,
        "raw_data_modified": False,
        "original_annotation_images_modified": False,
        "export_data_modified": False,
        "visual_annotation_validation": "PENDING",
        "near_duplicate_validation": "PENDING",
        "limitations": [
            "Perceptual hash similarity supports image "
            "identity checks but does not prove exact "
            "geometric equivalence.",
            "Exported images may contain JPEG "
            "re-encoding differences.",
            "Bounding box semantic quality requires "
            "visual validation.",
            "Near-duplicate leakage detection remains "
            "a separate validation stage.",
        ],
        "integration_status": "COMPLETED",
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with TemporaryDirectory(
        prefix="dataset3_integration_",
        dir=ANNOTATION_ROOT,
    ) as temporary:
        temporary_root = Path(temporary)
        staged_output = temporary_root / "integrated"

        count = write_integrated_dataset(
            staged_output,
            records,
        )

        if count != len(records):
            raise ValueError(
                "Integration manifest count mismatch"
            )

        staged_report = temporary_root / "summary.json"

        staged_report.write_text(
            json.dumps(report, indent=4) + "\n",
            encoding="utf-8",
        )

        staged_output.rename(INTEGRATED_ROOT)

        try:
            with REPORT_PATH.open(
                "x",
                encoding="utf-8",
            ) as file:
                file.write(
                    staged_report.read_text(
                        encoding="utf-8"
                    )
                )

        except Exception:
            shutil.rmtree(INTEGRATED_ROOT)
            raise

    for split, summary in split_reports.items():
        print(f"\n{split.upper()}")
        print(
            f"Exported images: "
            f"{summary['exported_images']}"
        )
        print(
            f"Integrated images: "
            f"{summary['integrated_images']}"
        )
        print(
            f"Integrated labels: "
            f"{summary['integrated_labels']}"
        )
        print(
            f"Integrated objects: "
            f"{summary['integrated_objects']}"
        )
        print(
            "Object distribution:",
            summary["object_class_distribution"],
        )
        print(
            "Source class distribution:",
            summary["source_class_distribution"],
        )
        print(
            "Transformations:",
            summary["transformation_distribution"],
        )
        print(
            "Clipped bounding boxes:",
            summary["clipped_bounding_boxes"],
        )

    print("\n" + "=" * 60)
    print("INTEGRATION COMPLETED")
    print("=" * 60)

    print(f"Total exported images: 353")
    print(f"Total integrated images: {len(records)}")
    print(f"Total integrated labels: {len(records)}")
    print(f"Total exported objects: {total_exported_objects}")
    print(
        f"Total integrated objects: "
        f"{total_integrated_objects}"
    )
    print(f"Excluded objects: {total_excluded_objects}")
    print(f"Clipped boxes: {total_clipped_boxes}")
    print("Excluded original images: 2")
    print("Remaining pixel duplicate groups: 0")
    print("Original test split preserved: True")
    print("Raw data modified: False")
    print("Export data modified: False")

    print(
        f"\nOutput: {relative_path(INTEGRATED_ROOT)}"
    )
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
    ) as error:
        print(f"\n[ERROR] {error}")
        raise SystemExit(1)
