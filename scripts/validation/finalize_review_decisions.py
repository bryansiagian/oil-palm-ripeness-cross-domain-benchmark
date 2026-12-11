
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.validation.reconcile_review_decisions import (
    PROJECT_ROOT,
    REPORT_ROOT,
    QUEUE_PATH,
    HASH_INDEX_PATH,
    ANALYSIS_PATH,
    DECISIONS_PATH,
    PRIORITIES,
    read_json,
    load_hash_index,
    load_queue,
    load_decisions,
    verify_inputs,
    reconcile_decisions,
    build_progress,
    resolve_image,
    file_hash,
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

SUMMARY_PATH = (
    REPORT_ROOT / "final_review_summary.json"
)

CONFIRMED_PATH = (
    REPORT_ROOT / "confirmed_leakage_pairs.csv"
)

SNAPSHOT_PATH = (
    REPORT_ROOT / "review_dataset_snapshot.csv"
)

CONFIRMED_FIELDS = [
    "pair_key",
    "review_id",
    "pair_id",
    "group_id",
    "priority",
    "candidate_type",
    "relationship",
    "split_combination",
    "dataset_a",
    "split_a",
    "image_a",
    "label_a",
    "sha256_a",
    "dataset_b",
    "split_b",
    "image_b",
    "label_b",
    "sha256_b",
    "hamming_distance",
    "review_status",
    "review_notes",
    "reviewer",
    "reviewed_at",
]

SNAPSHOT_FIELDS = [
    "dataset",
    "split",
    "image_path",
    "label_path",
    "image_sha256",
    "label_sha256",
    "object_count",
    "unripe_objects",
    "ripe_objects",
    "confirmed_leakage_member",
]


def relative_path(path):
    return path.relative_to(
        PROJECT_ROOT
    ).as_posix()


def write_csv(path, fields, rows):
    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(rows)


def validate_review_completion(
    queue,
    retained,
    excluded,
):
    if excluded:
        raise ValueError(
            f"{len(excluded)} saved decisions "
            "failed reconciliation."
        )

    decisions = {
        row["pair_key"]: row
        for row in retained
    }

    priority_queue = {
        key: row
        for key, row in queue.items()
        if row["priority"] != "P4_LOW"
    }

    missing = (
        set(priority_queue) - set(decisions)
    )

    if missing:
        raise ValueError(
            f"Unreviewed priority pairs: "
            f"{len(missing)}"
        )

    unresolved = []

    for key in priority_queue:

        decision = decisions[key]

        if decision["review_status"] not in (
            "confirmed",
            "rejected",
        ):
            unresolved.append(key)

        if not decision["reviewer"].strip():
            raise ValueError(
                f"Missing reviewer: {key}"
            )

        timestamp = datetime.fromisoformat(
            decision["reviewed_at"].replace(
                "Z", "+00:00"
            )
        )

        if timestamp.tzinfo is None:
            raise ValueError(
                f"Missing review timezone: {key}"
            )

    if unresolved:
        raise ValueError(
            f"Unresolved priority pairs: "
            f"{len(unresolved)}"
        )

    return decisions, priority_queue


def build_confirmed_pairs(
    decisions,
    priority_queue,
):
    confirmed = []

    for key, candidate in priority_queue.items():

        decision = decisions[key]

        if decision["review_status"] != "confirmed":
            continue

        if (
            candidate["dataset_a"]
            == candidate["dataset_b"]
            and candidate["split_a"]
            == candidate["split_b"]
        ):
            raise ValueError(
                f"Unexpected same-split priority "
                f"candidate: {key}"
            )

        confirmed.append({
            **candidate,
            **decision,
            "label_a": candidate["label_a"],
            "label_b": candidate["label_b"],
            "split_combination": (
                candidate["split_combination"]
            ),
        })

    return sorted(
        confirmed,
        key=lambda row: row["review_id"],
    )


def build_distribution(
    decisions,
    priority_queue,
):
    dataset_stats = {}

    for dataset in DATASETS:

        counts = Counter()
        confirmed_images = set()

        split_combinations = {}

        for key, candidate in priority_queue.items():

            if dataset not in (
                candidate["dataset_a"],
                candidate["dataset_b"],
            ):
                continue

            decision = decisions[key]

            status = decision["review_status"]

            counts["total"] += 1
            counts[status] += 1

            combination = candidate[
                "split_combination"
            ]

            if combination not in split_combinations:
                split_combinations[
                    combination
                ] = Counter()

            split_combinations[
                combination
            ][status] += 1

            if status == "confirmed":

                for side in ("a", "b"):
                    if (
                        candidate[f"dataset_{side}"]
                        == dataset
                    ):
                        confirmed_images.add(
                            candidate[f"image_{side}"]
                        )

        dataset_stats[dataset] = {
            "total_reviewed": counts["total"],
            "confirmed": counts["confirmed"],
            "rejected": counts["rejected"],
            "uncertain": counts["uncertain"],
            "unique_confirmed_images": (
                len(confirmed_images)
            ),
            "confirmation_rate": round(
                counts["confirmed"]
                / counts["total"] * 100,
                4,
            ) if counts["total"] else 0.0,
            "split_combinations": {
                combination: {
                    "confirmed": values["confirmed"],
                    "rejected": values["rejected"],
                }
                for combination, values
                in sorted(
                    split_combinations.items()
                )
            },
        }

    return dataset_stats


def read_label_statistics(label_path):
    counts = Counter()

    with label_path.open(
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1,
        ):

            parts = line.strip().split()

            if not parts:
                continue

            if len(parts) != 5:
                raise ValueError(
                    f"Invalid annotation: "
                    f"{label_path}:{line_number}"
                )

            class_id = int(parts[0])

            if class_id not in (0, 1):
                raise ValueError(
                    f"Unexpected class ID: "
                    f"{label_path}:{line_number}"
                )

            counts[class_id] += 1

    if sum(counts.values()) == 0:
        raise ValueError(
            f"Empty annotation: {label_path}"
        )

    return {
        "object_count": sum(counts.values()),
        "unripe_objects": counts[0],
        "ripe_objects": counts[1],
    }


def build_dataset_snapshot(
    hash_index,
    confirmed_pairs,
):
    confirmed_images = {
        row[f"image_{side}"]
        for row in confirmed_pairs
        for side in ("a", "b")
    }

    records = []
    statistics = Counter()

    print("\nBUILDING DATASET SNAPSHOT")

    for index, (
        image_path,
        metadata,
    ) in enumerate(
        sorted(hash_index.items()),
        start=1,
    ):

        dataset = metadata["dataset"]
        split = metadata["split"]

        if dataset not in DATASETS:
            raise ValueError(
                f"Unexpected dataset: {dataset}"
            )

        if split not in SPLITS:
            raise ValueError(
                f"Unexpected split: {split}"
            )

        image = resolve_image(image_path)

        label = resolve_image(
            metadata["label_path"]
        )

        image_sha256 = file_hash(image)

        if image_sha256 != metadata["sha256"]:
            raise ValueError(
                f"Image hash mismatch: {image_path}"
            )

        label_sha256 = file_hash(label)

        label_stats = read_label_statistics(
            label
        )

        if file_hash(label) != label_sha256:
            raise ValueError(
                f"Label changed during snapshot: "
                f"{label}"
            )

        records.append({
            "dataset": dataset,
            "split": split,
            "image_path": image_path,
            "label_path": metadata["label_path"],
            "image_sha256": image_sha256,
            "label_sha256": label_sha256,
            **label_stats,
            "confirmed_leakage_member": (
                image_path in confirmed_images
            ),
        })

        statistics["images"] += 1

        statistics.update(label_stats)

        if (
            index % 1000 == 0
            or index == len(hash_index)
        ):
            print(
                f"  Snapshotted: "
                f"{index}/{len(hash_index)}"
            )

    return records, statistics


def validate_snapshot(records):
    seen_images = set()
    seen_labels = set()

    for row in records:

        image_path = row["image_path"]
        label_path = row["label_path"]

        if image_path in seen_images:
            raise ValueError(
                f"Duplicate snapshot image: "
                f"{image_path}"
            )

        if label_path in seen_labels:
            raise ValueError(
                f"Duplicate snapshot label: "
                f"{label_path}"
            )

        seen_images.add(image_path)
        seen_labels.add(label_path)

    return len(seen_images)


def validate_annotation_report(
    snapshot_records,
):
    annotation_path = (
        REPORT_ROOT
        / "annotation_validation_summary.json"
    )

    annotation_report = read_json(
        annotation_path
    )

    if (
        annotation_report["validation_status"]
        != "PASSED"
    ):
        raise ValueError(
            "Annotation validation has not passed."
        )

    if set(
        annotation_report["requested_datasets"]
    ) != set(DATASETS):
        raise ValueError(
            "Annotation report dataset mismatch."
        )

    if annotation_report["execution_errors"]:
        raise ValueError(
            "Annotation report contains errors."
        )

    for dataset in DATASETS:

        for split in SPLITS:

            rows = [
                row
                for row in snapshot_records
                if row["dataset"] == dataset
                and row["split"] == split
            ]

            expected = (
                annotation_report["datasets"]
                [dataset]["splits"][split]
            )

            actual = {
                "images": len(rows),
                "objects": sum(
                    row["object_count"]
                    for row in rows
                ),
                "Unripe": sum(
                    row["unripe_objects"]
                    for row in rows
                ),
                "Ripe": sum(
                    row["ripe_objects"]
                    for row in rows
                ),
            }

            expected_counts = {
                "images": expected["valid_images"],
                "objects": expected["valid_objects"],
                "Unripe": expected[
                    "class_counts"
                ]["Unripe"],
                "Ripe": expected[
                    "class_counts"
                ]["Ripe"],
            }

            if actual != expected_counts:
                raise ValueError(
                    f"Annotation snapshot mismatch: "
                    f"{dataset}/{split}"
                )

    return file_hash(annotation_path)


def main():
    print("=" * 65)
    print("M5.5.4 - FINAL REVIEW DECISION VALIDATION")
    print("=" * 65)

    print("\nLoading review artifacts...")

    input_paths = [
        QUEUE_PATH,
        HASH_INDEX_PATH,
        ANALYSIS_PATH,
        DECISIONS_PATH,
        REPORT_ROOT
        / "annotation_validation_summary.json",
    ]

    input_hashes = {
        relative_path(path): file_hash(path)
        for path in input_paths
    }

    queue = load_queue()

    hash_index = load_hash_index()

    analysis = read_json(ANALYSIS_PATH)

    saved_decisions = load_decisions()

    verify_inputs(
        queue,
        hash_index,
        analysis,
    )

    if set(
        row["dataset"]
        for row in hash_index.values()
    ) != set(DATASETS):
        raise ValueError(
            "Expected all three datasets."
        )

    print("Reconciling review decisions...")

    retained, excluded = reconcile_decisions(
        saved_decisions,
        queue,
        hash_index,
    )

    decisions, priority_queue = (
        validate_review_completion(
            queue,
            retained,
            excluded,
        )
    )

    progress = build_progress(
        queue,
        retained,
    )

    confirmed_pairs = build_confirmed_pairs(
        decisions,
        priority_queue,
    )

    distribution = build_distribution(
        decisions,
        priority_queue,
    )

    confirmed_images = {
        row[f"image_{side}"]
        for row in confirmed_pairs
        for side in ("a", "b")
    }

    confirmed_count = len(confirmed_pairs)

    rejected_count = sum(
        decisions[key]["review_status"]
        == "rejected"
        for key in priority_queue
    )

    if (
        confirmed_count + rejected_count
        != len(priority_queue)
    ):
        raise ValueError(
            "Priority decision accounting mismatch."
        )

    snapshot_records, statistics = (
        build_dataset_snapshot(
            hash_index,
            confirmed_pairs,
        )
    )

    snapshot_images = validate_snapshot(
        snapshot_records
    )

    annotation_report_hash = (
        validate_annotation_report(
            snapshot_records
        )
    )

    for path in input_paths:

        key = relative_path(path)

        if file_hash(path) != input_hashes[key]:
            raise ValueError(
                f"Input changed during validation: "
                f"{path}"
            )

    split_distribution = {}

    for dataset in DATASETS:

        split_distribution[dataset] = {}

        for split in SPLITS:

            rows = [
                row
                for row in snapshot_records
                if row["dataset"] == dataset
                and row["split"] == split
            ]

            split_distribution[dataset][split] = {
                "total_images": len(rows),
                "total_objects": sum(
                    row["object_count"]
                    for row in rows
                ),
                "unripe_objects": sum(
                    row["unripe_objects"]
                    for row in rows
                ),
                "ripe_objects": sum(
                    row["ripe_objects"]
                    for row in rows
                ),
                "confirmed_leakage_images": sum(
                    row["confirmed_leakage_member"]
                    for row in rows
                ),
            }

    REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    with TemporaryDirectory(
        prefix="final_review_",
        dir=REPORT_ROOT,
    ) as temporary:

        temporary_root = Path(temporary)

        staged_confirmed = (
            temporary_root
            / CONFIRMED_PATH.name
        )

        staged_snapshot = (
            temporary_root
            / SNAPSHOT_PATH.name
        )

        staged_summary = (
            temporary_root
            / SUMMARY_PATH.name
        )

        write_csv(
            staged_confirmed,
            CONFIRMED_FIELDS,
            confirmed_pairs,
        )

        write_csv(
            staged_snapshot,
            SNAPSHOT_FIELDS,
            snapshot_records,
        )

        summary = {
            "stage": "M5.5.4",
            "operation": (
                "final_review_decision_validation"
            ),
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "datasets": list(DATASETS),
            "review_scope": "priority_pairs_P0_to_P3",
            "input_artifact_sha256": input_hashes,
            "annotation_validation_sha256": (
                annotation_report_hash
            ),
            "totals": {
                "all_candidates": len(queue),
                "priority_candidates": (
                    len(priority_queue)
                ),
                "reviewed_priority_pairs": (
                    len(priority_queue)
                ),
                "confirmed": confirmed_count,
                "rejected": rejected_count,
                "uncertain": 0,
                "pending_priority_pairs": 0,
                "unique_confirmed_leakage_images": (
                    len(confirmed_images)
                ),
                "confirmation_rate_percent": round(
                    confirmed_count
                    / len(priority_queue) * 100,
                    4,
                ) if priority_queue else 0.0,
                "resolved_priority_percent": 100.0,
                "saved_decisions": len(
                    saved_decisions
                ),
                "excluded_decisions": len(excluded),
            },
            "priority_progress": progress,
            "dataset_distribution": distribution,
            "split_distribution": split_distribution,
            "dataset_snapshot": {
                "images": snapshot_images,
                "labels": snapshot_images,
                "objects": statistics["object_count"],
                "unripe_objects": (
                    statistics["unripe_objects"]
                ),
                "ripe_objects": (
                    statistics["ripe_objects"]
                ),
                "image_hashes_verified": True,
                "label_hashes_recorded": True,
                "label_hash_history_verified": False,
                "label_statistics_verified": True,
            },
            "output_artifacts": {
                relative_path(CONFIRMED_PATH): (
                    file_hash(staged_confirmed)
                ),
                relative_path(SNAPSHOT_PATH): (
                    file_hash(staged_snapshot)
                ),
            },
            "limitations": [
                (
                    "Manual review decisions are based "
                    "on human visual assessment."
                ),
                (
                    "Only P0-P3 priority candidates "
                    "are required to be resolved."
                ),
                (
                    "Unreviewed same-split candidates "
                    "are not treated as confirmed edges."
                ),
                (
                    "Label hashes establish a current "
                    "baseline, not historical integrity."
                ),
                (
                    "Perceptual hashing may miss rotated "
                    "or substantially changed images."
                ),
                (
                    "Confirmed pairs do not directly "
                    "determine the number of exclusions."
                ),
            ],
            "dataset_modified": False,
            "images_removed": 0,
            "review_decisions_modified": False,
            "review_validation_status": "PASSED",
            "approved_for_mitigation_planning": True,
            "approved_for_final_benchmark": False,
        }

        staged_summary.write_text(
            json.dumps(
                summary,
                indent=4,
            ) + "\n",
            encoding="utf-8",
        )

        staged_confirmed.replace(
            CONFIRMED_PATH
        )

        staged_snapshot.replace(
            SNAPSHOT_PATH
        )

        staged_summary.replace(
            SUMMARY_PATH
        )

    print("\n" + "=" * 65)
    print("FINAL REVIEW VALIDATION SUMMARY")
    print("=" * 65)

    for dataset, stats in distribution.items():

        print(f"\n{dataset.upper()}")

        print(
            "  Reviewed                :",
            stats["total_reviewed"],
        )

        print(
            "  Confirmed               :",
            stats["confirmed"],
        )

        print(
            "  Rejected                :",
            stats["rejected"],
        )

        print(
            "  Unique confirmed images :",
            stats["unique_confirmed_images"],
        )

    print("\n" + "-" * 65)

    print(
        "Priority pairs         :",
        len(priority_queue),
    )

    print(
        "Reviewed               :",
        len(priority_queue),
    )

    print(
        "Confirmed pairs        :",
        confirmed_count,
    )

    print(
        "Rejected pairs         :",
        rejected_count,
    )

    print("Uncertain              : 0")
    print("Priority pending       : 0")

    print(
        "Unique leakage images  :",
        len(confirmed_images),
    )

    print(
        "Snapshot images        :",
        snapshot_images,
    )

    print(
        "Snapshot labels        :",
        snapshot_images,
    )

    print(
        "Snapshot objects       :",
        statistics["object_count"],
    )

    print(
        "Unripe objects         :",
        statistics["unripe_objects"],
    )

    print(
        "Ripe objects           :",
        statistics["ripe_objects"],
    )

    print("Excluded decisions     : 0")
    print("Dataset modified       : False")
    print("Images removed         : 0")
    print("Validation status      : PASSED")
    print("Mitigation planning    : APPROVED")
    print("Final benchmark        : NOT YET APPROVED")

    print(
        f"\nSummary: "
        f"{relative_path(SUMMARY_PATH)}"
    )

    print(
        f"Confirmed pairs: "
        f"{relative_path(CONFIRMED_PATH)}"
    )

    print(
        f"Dataset snapshot: "
        f"{relative_path(SNAPSHOT_PATH)}"
    )

    print("=" * 65)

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

        print("Validation status: FAILED")

        raise SystemExit(1)
