
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    PROJECT_ROOT / "data/annotation/dataset3/integrated_v4"
)

REPORT_ROOT = PROJECT_ROOT / "results/preprocessing"

INTEGRATION_REPORT = (
    REPORT_ROOT
    / "dataset3_annotation_integration_summary.json"
)

VALIDATION_REPORT = (
    REPORT_ROOT
    / "dataset3_annotation_validation_summary.json"
)

REVISION_REPORT = (
    REPORT_ROOT
    / "dataset3_annotation_revision_v4_summary.json"
)

OUTPUT_REPORT = (
    REPORT_ROOT
    / "dataset3_annotation_final_validation_summary.json"
)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--confirm-visual-review",
        action="store_true",
        help="Confirm that all required visual reviews passed.",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("DATASET 3 FINAL ANNOTATION VALIDATION")
    print("=" * 60)

    if not args.confirm_visual_review:
        raise ValueError(
            "Visual review must be explicitly confirmed."
        )

    if OUTPUT_REPORT.exists():
        raise FileExistsError(OUTPUT_REPORT)

    integration = load_json(INTEGRATION_REPORT)
    validation = load_json(VALIDATION_REPORT)
    revision = load_json(REVISION_REPORT)

    if integration["integration_status"] != "COMPLETED":
        raise ValueError("Integration is incomplete.")

    if validation["technical_validation_status"] != "PASSED":
        raise ValueError("Initial validation failed.")

    if revision["revision_status"] != "COMPLETED":
        raise ValueError("Annotation revision is incomplete.")

    if revision["technical_validation_status"] != "PASSED":
        raise ValueError("Revised dataset validation failed.")

    expected_totals = {
        "images": 352,
        "labels": 352,
        "objects": 363,
        "class_mismatch_images": 0,
        "unexpected_annotation_changes": 0,
        "exact_file_duplicate_groups": 0,
        "pixel_duplicate_groups": 0,
    }

    for key, expected in expected_totals.items():
        if revision["totals"][key] != expected:
            raise ValueError(
                f"Unexpected value for {key}"
            )

    if not revision["original_test_split_preserved"]:
        raise ValueError(
            "Original test split was not preserved."
        )

    manifest_path = (
        DATASET_ROOT / "integration_manifest.csv"
    )

    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    report = {
        "dataset": "dataset3",
        "stage": "M4.6.6",
        "finalized_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "approved_dataset": (
            DATASET_ROOT.relative_to(
                PROJECT_ROOT
            ).as_posix()
        ),
        "integration_manifest_sha256": file_hash(
            manifest_path
        ),
        "target_classes": {
            0: "Unripe",
            1: "Ripe",
        },
        "roboflow_test_version": 4,
        "splits": revision["splits"],
        "totals": revision["totals"],
        "duplicate_exclusions": (
            integration["excluded_images"]
        ),
        "annotation_correction": (
            revision["correction"]
        ),
        "source_reports": {
            "integration": {
                "path": INTEGRATION_REPORT.name,
                "sha256": file_hash(INTEGRATION_REPORT),
            },
            "initial_validation": {
                "path": VALIDATION_REPORT.name,
                "sha256": file_hash(VALIDATION_REPORT),
            },
            "revision": {
                "path": REVISION_REPORT.name,
                "sha256": file_hash(REVISION_REPORT),
            },
        },
        "visual_review": {
            "status": "PASSED",
            "confirmation_method": (
                "Explicit reviewer confirmation"
            ),
            "corrected_annotation_reviewed": True,
            "remaining_visual_review_issues": 0,
        },
        "technical_validation_status": "PASSED",
        "annotation_validation_status": "COMPLETED",
        "near_duplicate_validation_status": "PENDING",
        "original_test_split_preserved": True,
        "dataset_modified": False,
        "approved_for_validation_split": True,
        "approved_for_final_benchmark": False,
        "limitations": [
            "Visual review is based on selected samples, "
            "multi-object images, and the corrected annotation.",
            "Near-duplicate leakage assessment remains "
            "pending in milestone M5.",
        ],
    }

    with OUTPUT_REPORT.open(
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=4)
        file.write("\n")

    print("Technical validation: PASSED")
    print("Visual review: PASSED")
    print("Class mismatches: 0")
    print("Total images: 352")
    print("Total objects: 363")
    print("Annotation validation: COMPLETED")
    print("Near-duplicate validation: PENDING")
    print("Approved for validation split: True")
    print("Approved for final benchmark: False")

    print(f"\nReport: {OUTPUT_REPORT}")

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
