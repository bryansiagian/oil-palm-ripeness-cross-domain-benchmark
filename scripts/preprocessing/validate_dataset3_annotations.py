
import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INTEGRATED_ROOT = (
    PROJECT_ROOT
    / "data/annotation/dataset3/integrated"
)

MANIFEST_PATH = (
    INTEGRATED_ROOT / "integration_manifest.csv"
)

INTEGRATION_REPORT_PATH = (
    PROJECT_ROOT
    / "results/preprocessing"
    / "dataset3_annotation_integration_summary.json"
)

REPORT_ROOT = PROJECT_ROOT / "results/preprocessing"

REPORT_PATH = (
    REPORT_ROOT
    / "dataset3_annotation_validation_summary.json"
)

MISMATCH_REPORT_PATH = (
    REPORT_ROOT
    / "dataset3_class_mismatches.csv"
)

VISUALIZATION_ROOT = (
    PROJECT_ROOT
    / "results/visualizations"
    / "dataset3_annotation_validation"
)

SPLITS = ("train", "test")

CLASSES = {
    0: "Unripe",
    1: "Ripe",
}

CLASS_IDS = {
    name: class_id
    for class_id, name in CLASSES.items()
}

CLASS_COLORS = {
    0: (37, 99, 235),
    1: (22, 163, 74),
}

EXPECTED = {
    "train": {
        "images": 278,
        "objects": 289,
        "Unripe": 129,
        "Ripe": 160,
    },
    "test": {
        "images": 74,
        "objects": 74,
        "Unripe": 35,
        "Ripe": 39,
    },
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
}

BBOX_TOLERANCE = 1e-6

RANDOM_SEED = 42
SAMPLES_PER_CLASS = 5
MAX_PREVIEW_SIZE = 1280

MISMATCH_FIELDS = [
    "filename",
    "split",
    "source_class",
    "annotated_classes",
    "object_count",
    "mismatch_type",
    "image_path",
    "label_path",
    "review_status",
    "review_notes",
]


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


def pixel_hash(image):
    digest = hashlib.sha256()

    digest.update(
        f"{image.width}x{image.height}:RGB:".encode()
    )

    digest.update(image.tobytes())

    return digest.hexdigest()


def load_manifest():
    with MANIFEST_PATH.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    manifest = {}

    for row in rows:
        filename = row["filename"]

        if filename in manifest:
            raise ValueError(
                f"Duplicate manifest filename: {filename}"
            )

        if row["split"] not in SPLITS:
            raise ValueError(
                f"Invalid manifest split: {filename}"
            )

        if row["source_class"] not in CLASS_IDS:
            raise ValueError(
                f"Invalid source class: {filename}"
            )

        manifest[filename] = row

    if len(manifest) != 352:
        raise ValueError(
            f"Expected 352 manifest entries, "
            f"found {len(manifest)}"
        )

    return manifest


def verify_integration_report():
    with INTEGRATION_REPORT_PATH.open(
        encoding="utf-8"
    ) as file:
        report = json.load(file)

    if report["integration_status"] != "COMPLETED":
        raise ValueError(
            "Dataset integration is not completed"
        )

    totals = report["totals"]

    expected_totals = {
        "integrated_images": 352,
        "integrated_labels": 352,
        "integrated_objects": 363,
        "clipped_bounding_boxes": 8,
        "remaining_pixel_duplicate_groups": 0,
    }

    for key, expected in expected_totals.items():
        if totals[key] != expected:
            raise ValueError(
                f"Integration report mismatch: {key}"
            )

    if not report["original_test_split_preserved"]:
        raise ValueError(
            "Original test split was not preserved"
        )

    return report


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


def validate_image(image_path):
    with Image.open(image_path) as image:
        image.verify()

    with Image.open(image_path) as image:
        orientation = image.getexif().get(274, 1)

        if orientation not in (None, 1):
            raise ValueError(
                f"Non-neutral EXIF orientation: "
                f"{image_path.name}"
            )

        image = image.convert("RGB")
        image.load()

        if image.width <= 0 or image.height <= 0:
            raise ValueError(
                f"Invalid dimensions: {image_path.name}"
            )

        return {
            "width": image.width,
            "height": image.height,
            "pixel_sha256": pixel_hash(image),
        }


def validate_label(label_path):
    annotations = []
    seen = set()

    content = label_path.read_text(
        encoding="utf-8-sig"
    )

    for line_number, line in enumerate(
        content.splitlines(),
        start=1,
    ):
        if not line.strip():
            continue

        context = (
            f"{label_path.name}:{line_number}"
        )

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(
                f"{context}: Expected five YOLO fields"
            )

        class_id = int(parts[0])

        if class_id not in CLASSES:
            raise ValueError(
                f"{context}: Invalid class ID {class_id}"
            )

        coordinates = tuple(
            map(float, parts[1:])
        )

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
                f"{context}: Coordinates outside [0, 1]"
            )

        x, y, width, height = coordinates

        if width <= 0 or height <= 0:
            raise ValueError(
                f"{context}: Invalid bounding box size"
            )

        xmin = x - width / 2
        ymin = y - height / 2
        xmax = x + width / 2
        ymax = y + height / 2

        if (
            xmin < -BBOX_TOLERANCE
            or ymin < -BBOX_TOLERANCE
            or xmax > 1 + BBOX_TOLERANCE
            or ymax > 1 + BBOX_TOLERANCE
        ):
            raise ValueError(
                f"{context}: Bounding box outside image"
            )

        key = (class_id, *coordinates)

        if key in seen:
            raise ValueError(
                f"{context}: Duplicate bounding box"
            )

        seen.add(key)

        annotations.append({
            "class_id": class_id,
            "class_name": CLASSES[class_id],
            "bbox": coordinates,
            "corners": (
                xmin,
                ymin,
                xmax,
                ymax,
            ),
        })

    if not annotations:
        raise ValueError(
            f"Empty annotation: {label_path.name}"
        )

    return annotations


def verify_manifest_entry(
    row,
    image_path,
    label_path,
    image_info,
    annotations,
):
    expected_image = (
        INTEGRATED_ROOT / row["integrated_image"]
    ).resolve()

    expected_label = (
        INTEGRATED_ROOT / row["integrated_label"]
    ).resolve()

    if image_path.resolve() != expected_image:
        raise ValueError(
            f"Manifest image path mismatch: "
            f"{image_path.name}"
        )

    if label_path.resolve() != expected_label:
        raise ValueError(
            f"Manifest label path mismatch: "
            f"{label_path.name}"
        )

    if file_hash(image_path) != (
        row["integrated_image_sha256"]
    ):
        raise ValueError(
            f"Image SHA256 mismatch: {image_path.name}"
        )

    if file_hash(label_path) != (
        row["integrated_label_sha256"]
    ):
        raise ValueError(
            f"Label SHA256 mismatch: {label_path.name}"
        )

    if image_info["pixel_sha256"] != (
        row["exported_pixel_sha256"]
    ):
        raise ValueError(
            f"Pixel SHA256 mismatch: {image_path.name}"
        )

    if image_info["width"] != int(row["width"]):
        raise ValueError(
            f"Image width mismatch: {image_path.name}"
        )

    if image_info["height"] != int(row["height"]):
        raise ValueError(
            f"Image height mismatch: {image_path.name}"
        )

    if len(annotations) != int(row["object_count"]):
        raise ValueError(
            f"Object count mismatch: {image_path.name}"
        )

    if row["annotation_status"] != "integrated":
        raise ValueError(
            f"Invalid annotation status: {image_path.name}"
        )


def analyze_class_consistency(
    row,
    image_path,
    label_path,
    annotations,
):
    source_class = row["source_class"]

    annotated_classes = {
        annotation["class_name"]
        for annotation in annotations
    }

    if annotated_classes == {source_class}:
        return None

    if source_class not in annotated_classes:
        mismatch_type = "source_class_absent"
    else:
        mismatch_type = "mixed_classes"

    return {
        "filename": row["filename"],
        "split": row["split"],
        "source_class": source_class,
        "annotated_classes": "|".join(
            sorted(annotated_classes)
        ),
        "object_count": len(annotations),
        "mismatch_type": mismatch_type,
        "image_path": relative_path(image_path),
        "label_path": relative_path(label_path),
        "review_status": "pending",
        "review_notes": "",
    }


def validate_split(split, manifest):
    print(f"\nValidating {split} split...")

    images = collect_files(
        INTEGRATED_ROOT / split / "images",
        IMAGE_EXTENSIONS,
    )

    labels = collect_files(
        INTEGRATED_ROOT / split / "labels",
        {".txt"},
    )

    missing_labels = set(images) - set(labels)
    orphan_labels = set(labels) - set(images)

    if missing_labels:
        raise ValueError(
            f"{split}: Missing labels: "
            f"{sorted(missing_labels)}"
        )

    if orphan_labels:
        raise ValueError(
            f"{split}: Orphan labels: "
            f"{sorted(orphan_labels)}"
        )

    expected_rows = {
        Path(filename).stem: row
        for filename, row in manifest.items()
        if row["split"] == split
    }

    if set(images) != set(expected_rows):
        raise ValueError(
            f"{split}: Manifest coverage mismatch"
        )

    if len(images) != EXPECTED[split]["images"]:
        raise ValueError(
            f"{split}: Unexpected image count"
        )

    records = []
    mismatches = []

    object_counts = Counter()
    source_counts = Counter()
    image_class_counts = Counter()
    mismatch_counts = Counter()
    dimensions = Counter()

    for index, stem in enumerate(
        sorted(images),
        start=1,
    ):
        image_path = images[stem]
        label_path = labels[stem]
        row = expected_rows[stem]

        image_info = validate_image(image_path)
        annotations = validate_label(label_path)

        verify_manifest_entry(
            row,
            image_path,
            label_path,
            image_info,
            annotations,
        )

        mismatch = analyze_class_consistency(
            row,
            image_path,
            label_path,
            annotations,
        )

        if mismatch is not None:
            mismatches.append(mismatch)

            mismatch_counts[
                mismatch["mismatch_type"]
            ] += 1

            print(
                f"[REVIEW] {row['filename']} | "
                f"source={row['source_class']} | "
                f"annotated="
                f"{mismatch['annotated_classes']} | "
                f"type={mismatch['mismatch_type']}"
            )

        object_counts.update(
            annotation["class_name"]
            for annotation in annotations
        )

        image_class_counts.update({
            annotation["class_name"]
            for annotation in annotations
        })

        source_counts[row["source_class"]] += 1

        dimensions[
            f"{image_info['width']}x"
            f"{image_info['height']}"
        ] += 1

        records.append({
            "filename": row["filename"],
            "split": split,
            "source_class": row["source_class"],
            "image_path": image_path,
            "label_path": label_path,
            "annotations": annotations,
            "pixel_sha256": image_info["pixel_sha256"],
            "image_sha256":
                row["integrated_image_sha256"],
            "original_pixel_sha256":
                row["original_pixel_sha256"],
            "requires_class_review":
                mismatch is not None,
        })

        if index % 50 == 0 or index == len(images):
            print(
                f"Validated {index}/{len(images)} images"
            )

    total_objects = sum(object_counts.values())

    if total_objects != EXPECTED[split]["objects"]:
        raise ValueError(
            f"{split}: Unexpected object count"
        )

    for name in CLASSES.values():
        if object_counts[name] != EXPECTED[split][name]:
            raise ValueError(
                f"{split}: Unexpected {name} object count"
            )

    summary = {
        "images": len(images),
        "labels": len(labels),
        "valid_images": len(records),
        "valid_labels": len(records),
        "valid_objects": total_objects,
        "missing_labels": 0,
        "orphan_labels": 0,
        "corrupted_images": 0,
        "invalid_labels": 0,
        "invalid_bounding_boxes": 0,
        "duplicate_bounding_boxes": 0,
        "image_integrity_failures": 0,
        "label_integrity_failures": 0,
        "source_class_distribution": {
            name: source_counts[name]
            for name in CLASSES.values()
        },
        "object_class_distribution": {
            name: object_counts[name]
            for name in CLASSES.values()
        },
        "images_per_annotated_class": {
            name: image_class_counts[name]
            for name in CLASSES.values()
        },
        "image_dimensions": dict(dimensions),
        "class_review_required_images": len(mismatches),
        "class_mismatch_types": dict(mismatch_counts),
        "technical_validation_status": "PASSED",
    }

    return records, mismatches, summary


def verify_uniqueness(records):
    hash_fields = (
        "image_sha256",
        "pixel_sha256",
        "original_pixel_sha256",
    )

    for field in hash_fields:
        seen = {}

        for record in records:
            digest = record[field]

            if digest in seen:
                raise ValueError(
                    f"Duplicate detected ({field}): "
                    f"{seen[digest]} and "
                    f"{record['filename']}"
                )

            seen[digest] = record["filename"]

    return {
        "unique_file_hashes": len(records),
        "unique_integrated_pixel_hashes": len(records),
        "unique_original_pixel_hashes": len(records),
        "exact_file_duplicate_groups": 0,
        "pixel_duplicate_groups": 0,
    }


def load_font(size):
    for font_name in (
        "arial.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(
                font_name,
                size,
            )
        except OSError:
            continue

    return ImageFont.load_default()


def draw_annotation(record, destination):
    with Image.open(record["image_path"]) as source:
        image = source.convert("RGB")

    image.thumbnail(
        (MAX_PREVIEW_SIZE, MAX_PREVIEW_SIZE),
        Image.Resampling.LANCZOS,
    )

    width, height = image.size

    header_height = 72

    canvas = Image.new(
        "RGB",
        (width, height + header_height),
        (24, 24, 27),
    )

    canvas.paste(
        image,
        (0, header_height),
    )

    draw = ImageDraw.Draw(canvas)

    title_font = load_font(20)
    label_font = load_font(16)

    draw.text(
        (12, 8),
        record["filename"],
        fill="white",
        font=title_font,
    )

    annotated_classes = sorted({
        annotation["class_name"]
        for annotation in record["annotations"]
    })

    header = (
        f"Source: {record['source_class']} | "
        f"Annotated: {', '.join(annotated_classes)}"
    )

    draw.text(
        (12, 38),
        header,
        fill=(
            (251, 191, 36)
            if record["requires_class_review"]
            else (212, 212, 216)
        ),
        font=label_font,
    )

    line_width = max(
        2,
        round(min(width, height) / 220),
    )

    for annotation in record["annotations"]:
        xmin, ymin, xmax, ymax = (
            annotation["corners"]
        )

        x1 = max(
            0,
            min(width - 1, round(xmin * width)),
        )

        y1 = max(
            0,
            min(height - 1, round(ymin * height)),
        ) + header_height

        x2 = max(
            0,
            min(width - 1, round(xmax * width)),
        )

        y2 = max(
            0,
            min(height - 1, round(ymax * height)),
        ) + header_height

        color = CLASS_COLORS[
            annotation["class_id"]
        ]

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=line_width,
        )

        label = annotation["class_name"]

        text_bbox = draw.textbbox(
            (0, 0),
            label,
            font=label_font,
        )

        text_width = (
            text_bbox[2] - text_bbox[0]
        ) + 12

        text_height = (
            text_bbox[3] - text_bbox[1]
        ) + 10

        label_x = max(
            0,
            min(x1, width - text_width),
        )

        label_y = max(
            header_height,
            y1 - text_height,
        )

        draw.rectangle(
            (
                label_x,
                label_y,
                label_x + text_width,
                label_y + text_height,
            ),
            fill=color,
        )

        draw.text(
            (
                label_x + 6,
                label_y + 3 - text_bbox[1],
            ),
            label,
            fill="white",
            font=label_font,
        )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    canvas.save(
        destination,
        format="JPEG",
        quality=95,
    )


def generate_visualizations(records):
    rng = random.Random(RANDOM_SEED)

    sample_count = 0
    mismatch_count = 0
    multi_object_count = 0

    for split in SPLITS:
        for class_name in CLASSES.values():
            candidates = [
                record
                for record in records
                if record["split"] == split
                and any(
                    annotation["class_name"] == class_name
                    for annotation in record["annotations"]
                )
            ]

            candidates.sort(
                key=lambda record: record["filename"]
            )

            selected = rng.sample(
                candidates,
                min(
                    SAMPLES_PER_CLASS,
                    len(candidates),
                ),
            )

            for record in selected:
                destination = (
                    VISUALIZATION_ROOT
                    / "samples"
                    / split
                    / class_name.lower()
                    / record["filename"]
                )

                draw_annotation(
                    record,
                    destination,
                )

                sample_count += 1

    for record in records:
        if record["requires_class_review"]:
            destination = (
                VISUALIZATION_ROOT
                / "class_mismatches"
                / record["split"]
                / record["filename"]
            )

            draw_annotation(
                record,
                destination,
            )

            mismatch_count += 1

        if len(record["annotations"]) > 1:
            destination = (
                VISUALIZATION_ROOT
                / "multi_object"
                / record["split"]
                / record["filename"]
            )

            draw_annotation(
                record,
                destination,
            )

            multi_object_count += 1

    return {
        "random_seed": RANDOM_SEED,
        "samples_per_class_per_split":
            SAMPLES_PER_CLASS,
        "sample_visualizations": sample_count,
        "class_mismatch_visualizations":
            mismatch_count,
        "multi_object_visualizations":
            multi_object_count,
        "total_visualization_files": (
            sample_count
            + mismatch_count
            + multi_object_count
        ),
        "output_directory": relative_path(
            VISUALIZATION_ROOT
        ),
    }


def write_mismatch_report(mismatches):
    with MISMATCH_REPORT_PATH.open(
        "x",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=MISMATCH_FIELDS,
        )

        writer.writeheader()
        writer.writerows(mismatches)


def main():
    print("=" * 60)
    print("DATASET 3 ANNOTATION VALIDATION")
    print("=" * 60)

    for output in (
        REPORT_PATH,
        MISMATCH_REPORT_PATH,
        VISUALIZATION_ROOT,
    ):
        if output.exists():
            raise FileExistsError(
                f"Validation output already exists: "
                f"{output}"
            )

    verify_integration_report()

    manifest = load_manifest()

    classes = (
        INTEGRATED_ROOT / "classes.txt"
    ).read_text(
        encoding="utf-8"
    ).splitlines()

    if classes != ["Unripe", "Ripe"]:
        raise ValueError(
            "Invalid integrated class definitions"
        )

    records = []
    mismatches = []
    split_reports = {}

    for split in SPLITS:
        split_records, split_mismatches, summary = (
            validate_split(split, manifest)
        )

        records.extend(split_records)
        mismatches.extend(split_mismatches)

        split_reports[split] = summary

    uniqueness = verify_uniqueness(records)

    object_counts = Counter()
    source_counts = Counter()

    for record in records:
        object_counts.update(
            annotation["class_name"]
            for annotation in record["annotations"]
        )

        source_counts[record["source_class"]] += 1

    total_objects = sum(object_counts.values())

    if len(records) != 352:
        raise ValueError(
            "Unexpected total image count"
        )

    if total_objects != 363:
        raise ValueError(
            "Unexpected total object count"
        )

    if dict(object_counts) != {
        "Unripe": 164,
        "Ripe": 199,
    }:
        raise ValueError(
            "Unexpected total class distribution"
        )

    print("\nGenerating visualizations...")

    visualizations = generate_visualizations(
        records
    )

    mismatch_types = Counter(
        mismatch["mismatch_type"]
        for mismatch in mismatches
    )

    report = {
        "dataset": "dataset3",
        "stage": "M4.6",
        "source": relative_path(INTEGRATED_ROOT),
        "target_classes": CLASSES,
        "splits": split_reports,
        "totals": {
            "images": len(records),
            "labels": len(records),
            "valid_images": len(records),
            "valid_labels": len(records),
            "valid_objects": total_objects,
            "source_class_distribution":
                dict(source_counts),
            "object_class_distribution":
                dict(object_counts),
            "missing_labels": 0,
            "orphan_labels": 0,
            "corrupted_images": 0,
            "invalid_labels": 0,
            "invalid_bounding_boxes": 0,
            "duplicate_bounding_boxes": 0,
            **uniqueness,
        },
        "class_consistency": {
            "matching_images": (
                len(records) - len(mismatches)
            ),
            "review_required_images":
                len(mismatches),
            "mismatch_types":
                dict(mismatch_types),
            "report_path":
                relative_path(MISMATCH_REPORT_PATH),
            "review_status": (
                "PENDING"
                if mismatches
                else "NOT_REQUIRED"
            ),
            "policy": (
                "Source image-level labels are reference "
                "labels, not automatic object-level "
                "ground truth. Mismatches require "
                "manual review."
            ),
        },
        "visualizations": visualizations,
        "technical_validation_status": "PASSED",
        "visual_annotation_review_status": "PENDING",
        "near_duplicate_validation_status": "PENDING",
        "overall_validation_status": "REVIEW_REQUIRED",
        "original_test_split_preserved": True,
        "dataset_modified": False,
        "annotations_modified": False,
        "limitations": [
            "Technical validation does not establish "
            "semantic annotation correctness.",
            "Visual samples do not guarantee the "
            "quality of every annotation.",
            "Near-duplicate leakage detection is "
            "performed separately in M5.",
        ],
    }

    REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_mismatch_report(mismatches)

    with REPORT_PATH.open(
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
        )

        file.write("\n")

    for split, summary in split_reports.items():
        print(f"\n{split.upper()}")

        print(f"Images: {summary['images']}")
        print(f"Labels: {summary['labels']}")

        print(
            f"Objects: {summary['valid_objects']}"
        )

        print(
            "Object distribution:",
            summary["object_class_distribution"],
        )

        print(
            "Class review required:",
            summary["class_review_required_images"],
        )

        print(
            "Technical validation:",
            summary["technical_validation_status"],
        )

    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)

    print(f"Total images: {len(records)}")
    print(f"Total labels: {len(records)}")
    print(f"Total objects: {total_objects}")
    print(f"Object distribution: {dict(object_counts)}")
    print("Missing labels: 0")
    print("Orphan labels: 0")
    print("Corrupted images: 0")
    print("Invalid bounding boxes: 0")
    print("Duplicate bounding boxes: 0")
    print("Exact file duplicate groups: 0")
    print("Pixel duplicate groups: 0")

    print(
        f"Class review required: {len(mismatches)}"
    )

    print(
        "Mismatch types:",
        dict(mismatch_types),
    )

    print(
        "Sample visualizations:",
        visualizations["sample_visualizations"],
    )

    print(
        "Mismatch visualizations:",
        visualizations["class_mismatch_visualizations"],
    )

    print(
        "Multi-object visualizations:",
        visualizations["multi_object_visualizations"],
    )

    print("Technical validation: PASSED")
    print("Visual annotation review: PENDING")
    print("Overall validation: REVIEW_REQUIRED")
    print("Dataset modified: False")

    print(
        f"\nReport: {relative_path(REPORT_PATH)}"
    )

    print(
        f"Mismatch report: "
        f"{relative_path(MISMATCH_REPORT_PATH)}"
    )

    print(
        f"Visualizations: "
        f"{relative_path(VISUALIZATION_ROOT)}"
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
        SyntaxError,
    ) as error:
        print(f"\n[ERROR] {error}")
        raise SystemExit(1)
