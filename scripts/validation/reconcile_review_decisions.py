
import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_ROOT = (
    PROJECT_ROOT / "data/processed"
).resolve()

REPORT_ROOT = (
    PROJECT_ROOT / "results/validation"
)

QUEUE_PATH = (
    REPORT_ROOT / "leakage_review_queue.csv"
)

HASH_INDEX_PATH = (
    REPORT_ROOT / "perceptual_hashes.csv"
)

ANALYSIS_PATH = (
    REPORT_ROOT / "leakage_analysis_summary.json"
)

DECISIONS_PATH = (
    REPORT_ROOT / "leakage_review_decisions.csv"
)

SUMMARY_PATH = (
    REPORT_ROOT / "review_reconciliation_summary.json"
)

VALID_STATUSES = {
    "confirmed",
    "rejected",
    "uncertain",
}

PRIORITIES = (
    "P0_CRITICAL",
    "P1_HIGH",
    "P2_HIGH",
    "P3_MEDIUM",
    "P4_LOW",
)

DECISION_FIELDS = [
    "pair_key",
    "review_id",
    "pair_id",
    "group_id",
    "priority",
    "candidate_type",
    "relationship",
    "dataset_a",
    "split_a",
    "image_a",
    "sha256_a",
    "dataset_b",
    "split_b",
    "image_b",
    "sha256_b",
    "hamming_distance",
    "review_status",
    "review_notes",
    "reviewer",
    "reviewed_at",
]


def read_csv(path):
    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)
        return list(reader)


def read_json(path):
    with path.open(
        encoding="utf-8"
    ) as file:
        return json.load(file)


def pair_key(row):
    paths = sorted([
        row["image_a"],
        row["image_b"],
    ])

    return hashlib.sha256(
        "\n".join(paths).encode("utf-8")
    ).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def resolve_image(relative_path):
    path = (
        PROJECT_ROOT / relative_path
    ).resolve()

    if not path.is_relative_to(PROCESSED_ROOT):
        raise ValueError(
            f"Invalid dataset path: {path}"
        )

    if not path.is_file():
        raise FileNotFoundError(path)

    return path


def load_hash_index():
    index = {}

    for row in read_csv(HASH_INDEX_PATH):
        path = row["image_path"]

        if path in index:
            raise ValueError(
                f"Duplicate hash index path: {path}"
            )

        index[path] = row

    return index


def load_queue():
    queue = {}

    for row in read_csv(QUEUE_PATH):
        key = pair_key(row)

        if key in queue:
            raise ValueError(
                f"Duplicate queue pair: {key}"
            )

        if row["priority"] not in PRIORITIES:
            raise ValueError(
                f"Invalid priority: {row['priority']}"
            )

        queue[key] = row

    return queue


def load_decisions():
    if not DECISIONS_PATH.exists():
        return []

    return read_csv(DECISIONS_PATH)


def verify_inputs(queue, hash_index, analysis):
    totals = analysis["totals"]

    if analysis["analysis_status"] != "COMPLETED":
        raise ValueError(
            "Leakage analysis is incomplete."
        )

    if len(queue) != totals["total_candidate_pairs"]:
        raise ValueError(
            "Queue count mismatch."
        )

    if len(hash_index) != totals["total_images"]:
        raise ValueError(
            "Hash index count mismatch."
        )

    for row in queue.values():
        for side in ("a", "b"):
            image_path = row[f"image_{side}"]

            if image_path not in hash_index:
                raise ValueError(
                    f"Image missing from hash index: "
                    f"{image_path}"
                )

            indexed = hash_index[image_path]

            for field in ("dataset", "split"):
                if row[f"{field}_{side}"] != indexed[field]:
                    raise ValueError(
                        f"Queue metadata mismatch: "
                        f"{image_path}"
                    )

            if row[f"label_{side}"] != indexed["label_path"]:
                raise ValueError(
                    f"Label path mismatch: {image_path}"
                )


def reconcile_decisions(
    decisions,
    queue,
    hash_index,
):
    retained = []
    excluded = []

    seen_keys = set()

    hash_cache = {}

    def current_hash(path):
        if path not in hash_cache:
            hash_cache[path] = file_hash(
                resolve_image(path)
            )

        return hash_cache[path]

    for decision in decisions:
        key = decision["pair_key"]

        if key in seen_keys:
            raise ValueError(
                f"Duplicate saved decision: {key}"
            )

        seen_keys.add(key)

        if pair_key(decision) != key:
            raise ValueError(
                f"Invalid saved pair key: {key}"
            )

        status = decision["review_status"]

        if status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid review status: {status}"
            )

        if key not in queue:
            excluded.append({
                "pair_key": key,
                "reason": "pair_not_in_current_queue",
                "previous_decision": decision,
            })
            continue

        current = queue[key]

        previous_hashes = {
            decision["image_a"]: decision["sha256_a"],
            decision["image_b"]: decision["sha256_b"],
        }

        expected_paths = {
            current["image_a"],
            current["image_b"],
        }

        if set(previous_hashes) != expected_paths:
            raise ValueError(
                f"Pair path mismatch: {key}"
            )

        invalid_reason = None

        for path in expected_paths:
            try:
                actual = current_hash(path)

            except (OSError, ValueError) as error:
                invalid_reason = (
                    f"image_access_failed: {error}"
                )
                break

            indexed_hash = hash_index[path]["sha256"]

            if actual != indexed_hash:
                invalid_reason = (
                    f"current_image_hash_index_mismatch: "
                    f"{path}"
                )
                break

            if actual != previous_hashes[path]:
                invalid_reason = (
                    f"previous_image_hash_changed: {path}"
                )
                break

        if invalid_reason is None:
            for field in (
                "candidate_type",
                "relationship",
                "priority",
            ):
                if decision[field] != current[field]:
                    invalid_reason = (
                        f"candidate_metadata_changed: "
                        f"{field}"
                    )
                    break

        if invalid_reason is None:
            if int(
                decision["hamming_distance"]
            ) != int(
                current["hamming_distance"]
            ):
                invalid_reason = (
                    "hamming_distance_changed"
                )

        if invalid_reason is not None:
            excluded.append({
                "pair_key": key,
                "reason": invalid_reason,
                "previous_decision": decision,
            })
            continue

        updated = {
            field: current[field]
            for field in (
                "review_id",
                "pair_id",
                "group_id",
                "priority",
                "candidate_type",
                "relationship",
                "dataset_a",
                "split_a",
                "image_a",
                "dataset_b",
                "split_b",
                "image_b",
                "hamming_distance",
            )
        }

        updated.update({
            "pair_key": key,
            "sha256_a": previous_hashes[
                current["image_a"]
            ],
            "sha256_b": previous_hashes[
                current["image_b"]
            ],
            "review_status": status,
            "review_notes": decision["review_notes"],
            "reviewer": decision["reviewer"],
            "reviewed_at": decision["reviewed_at"],
        })

        retained.append(updated)

    return retained, excluded


def build_progress(queue, retained):
    retained_index = {
        row["pair_key"]: row
        for row in retained
    }

    progress = {}

    for priority in PRIORITIES:
        counts = Counter()

        for key, pair in queue.items():
            if pair["priority"] != priority:
                continue

            counts["total"] += 1

            decision = retained_index.get(key)

            status = (
                decision["review_status"]
                if decision is not None
                else "pending"
            )

            counts[status] += 1

        progress[priority] = {
            field: counts[field]
            for field in (
                "total",
                "confirmed",
                "rejected",
                "uncertain",
                "pending",
            )
        }

    return progress


def write_decisions(rows):
    temporary_path = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=REPORT_ROOT,
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)

            writer = csv.DictWriter(
                file,
                fieldnames=DECISION_FIELDS,
            )

            writer.writeheader()

            writer.writerows(
                sorted(
                    rows,
                    key=lambda row: (
                        row["review_id"],
                        row["pair_key"],
                    ),
                )
            )

        os.replace(
            temporary_path,
            DECISIONS_PATH,
        )

    finally:
        if temporary_path is not None:
            temporary_path.unlink(
                missing_ok=True
            )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Reconcile previous leakage review decisions "
            "against the current review queue."
        )
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help=(
            "Back up and update the review decisions file "
            "after reconciliation."
        ),
    )

    args = parser.parse_args()

    print("=" * 65)
    print("M5.5.2 - REVIEW DECISION RECONCILIATION")
    print("=" * 65)

    print(
        "Mode:",
        "APPLY" if args.apply else "DRY RUN",
    )

    analysis = read_json(ANALYSIS_PATH)
    queue = load_queue()
    hash_index = load_hash_index()
    decisions = load_decisions()

    verify_inputs(
        queue,
        hash_index,
        analysis,
    )

    retained, excluded = reconcile_decisions(
        decisions,
        queue,
        hash_index,
    )

    progress = build_progress(
        queue,
        retained,
    )

    if len(retained) + len(excluded) != len(decisions):
        raise ValueError(
            "Decision accounting mismatch."
        )

    potential_priorities = PRIORITIES[:4]

    potential_total = sum(
        progress[p]["total"]
        for p in potential_priorities
    )

    potential_reviewed = sum(
        progress[p]["confirmed"]
        + progress[p]["rejected"]
        + progress[p]["uncertain"]
        for p in potential_priorities
    )

    potential_uncertain = sum(
        progress[p]["uncertain"]
        for p in potential_priorities
    )

    backup_path = None

    # Never automatically discard decisions when the
    # current image bytes disagree with the hash index.
    integrity_errors = [
        row for row in excluded
        if row["reason"].startswith((
            "current_image_hash_index_mismatch:",
            "image_access_failed:",
        ))
    ]

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    applied = False

    if args.apply and not integrity_errors:
        if DECISIONS_PATH.exists():
            backup_directory = (
                PROJECT_ROOT
                / "data"
                / "annotation"
                / "review_backups"
            )

            backup_directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            backup_path = (
                backup_directory
                / f"leakage_review_decisions_{timestamp}.csv"
            )

            shutil.copy2(
                DECISIONS_PATH,
                backup_path,
            )

            if file_hash(backup_path) != file_hash(
                DECISIONS_PATH
            ):
                raise ValueError(
                    "Review decision backup failed."
                )

        write_decisions(retained)
        applied = True

    report = {
        "stage": "M5.5.2",
        "operation": "review_decision_reconciliation",
        "mode": "apply" if args.apply else "dry_run",
        "queue_sha256": file_hash(QUEUE_PATH),
        "hash_index_sha256": file_hash(HASH_INDEX_PATH),
        "total_candidate_pairs": len(queue),
        "previous_decisions": len(decisions),
        "retained_decisions": len(retained),
        "excluded_decisions": len(excluded),
        "integrity_errors": len(integrity_errors),
        "excluded_decision_details": excluded,
        "priority_progress": progress,
        "potential_leakage_review": {
            "total": potential_total,
            "reviewed": potential_reviewed,
            "pending": (
                potential_total - potential_reviewed
            ),
            "uncertain": potential_uncertain,
            "resolved": (
                potential_reviewed
                - potential_uncertain
            ),
        },
        "decisions_file_updated": applied,
        "backup_path": (
            str(backup_path.relative_to(PROJECT_ROOT))
            if backup_path is not None
            else None
        ),
        "dataset_modified": False,
        "label_hash_history_verified": False,
        "reconciliation_status": (
            "BLOCKED"
            if integrity_errors
            else "COMPLETED"
        ),
    }

    SUMMARY_PATH.write_text(
        json.dumps(report, indent=4) + "\n",
        encoding="utf-8",
    )

    print("\nPrevious decisions :", len(decisions))
    print("Retained decisions :", len(retained))
    print("Excluded decisions :", len(excluded))
    print("Integrity errors   :", len(integrity_errors))

    print("\nPRIORITY PROGRESS")

    for priority, counts in progress.items():
        print(
            f"  {priority:<15} | "
            f"Total: {counts['total']:>4} | "
            f"Confirmed: {counts['confirmed']:>4} | "
            f"Rejected: {counts['rejected']:>4} | "
            f"Uncertain: {counts['uncertain']:>4} | "
            f"Pending: {counts['pending']:>4}"
        )

    print("\nPOTENTIAL LEAKAGE REVIEW")

    for key, value in report[
        "potential_leakage_review"
    ].items():
        print(f"  {key:<12}: {value}")

    if backup_path is not None:
        print(f"\nBackup: {backup_path}")

    print(
        "\nDecisions file updated:",
        applied,
    )

    print("Dataset modified: False")

    print(
        "Reconciliation status:",
        report["reconciliation_status"],
    )

    print(f"Report: {SUMMARY_PATH}")

    return 1 if integrity_errors else 0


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
