
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_ROOT = PROJECT_ROOT / "results" / "validation"

EXACT_SUMMARY_PATH = (
    REPORT_ROOT / "exact_duplicate_summary.json"
)

EXACT_GROUPS_PATH = (
    REPORT_ROOT / "exact_duplicate_groups.csv"
)

NEAR_SUMMARY_PATH = (
    REPORT_ROOT / "near_duplicate_summary.json"
)

NEAR_PAIRS_PATH = (
    REPORT_ROOT / "near_duplicate_pairs.csv"
)

HASH_REPORT_PATH = (
    REPORT_ROOT / "perceptual_hashes.csv"
)

SUMMARY_PATH = (
    REPORT_ROOT / "leakage_analysis_summary.json"
)

QUEUE_PATH = (
    REPORT_ROOT / "leakage_review_queue.csv"
)

GROUPS_PATH = (
    REPORT_ROOT / "leakage_candidate_groups.csv"
)

SPLITS = ("train", "valid", "test")

PRIORITY_NAMES = {
    0: "P0_CRITICAL",
    1: "P1_HIGH",
    2: "P2_HIGH",
    3: "P3_MEDIUM",
    4: "P4_LOW",
}

QUEUE_FIELDS = [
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
    "dataset_b",
    "split_b",
    "image_b",
    "label_b",
    "hamming_distance",
    "review_status",
    "review_notes",
]

GROUP_FIELDS = [
    "group_id",
    "image_count",
    "candidate_pair_count",
    "potential_leakage_pair_count",
    "dataset_count",
    "datasets",
    "splits",
    "highest_priority",
    "contains_cross_split",
    "contains_cross_dataset",
    "image_path",
    "label_path",
    "dataset",
    "split",
]


class UnionFind:
    """Group connected candidate images."""

    def __init__(self):
        self.parent = {}
        self.rank = {}

    def add(self, item):
        if item not in self.parent:
            self.parent[item] = item
            self.rank[item] = 0

    def find(self, item):
        self.add(item)

        if self.parent[item] != item:
            self.parent[item] = self.find(
                self.parent[item]
            )

        return self.parent[item]

    def union(self, first, second):
        root_a = self.find(first)
        root_b = self.find(second)

        if root_a == root_b:
            return

        if self.rank[root_a] < self.rank[root_b]:
            root_a, root_b = root_b, root_a

        self.parent[root_b] = root_a

        if self.rank[root_a] == self.rank[root_b]:
            self.rank[root_a] += 1


def relative_path(path):
    return path.relative_to(PROJECT_ROOT).as_posix()


def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing report: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing report: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        return list(csv.DictReader(file))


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


def load_reports():
    """Load and verify upstream validation reports."""

    exact_summary = read_json(EXACT_SUMMARY_PATH)
    near_summary = read_json(NEAR_SUMMARY_PATH)

    if exact_summary["scan_status"] != "COMPLETED":
        raise ValueError(
            "Exact duplicate scan is incomplete."
        )

    if near_summary["scan_status"] != "COMPLETED":
        raise ValueError(
            "Near-duplicate scan is incomplete."
        )

    exact_datasets = set(
        exact_summary["requested_datasets"]
    )

    near_datasets = set(
        near_summary["requested_datasets"]
    )

    if exact_datasets != near_datasets:
        raise ValueError(
            "M5.3 and M5.4 dataset scope mismatch."
        )

    exact_total = exact_summary["totals"]["total_images"]
    near_total = near_summary["totals"]["total_images"]

    if exact_total != near_total:
        raise ValueError(
            "M5.3 and M5.4 image count mismatch."
        )

    near_pairs = read_csv(NEAR_PAIRS_PATH)
    exact_groups = read_csv(EXACT_GROUPS_PATH)
    hash_rows = read_csv(HASH_REPORT_PATH)

    expected_near_pairs = near_summary["totals"][
        "near_duplicate_candidate_pairs"
    ]

    if len(near_pairs) != expected_near_pairs:
        raise ValueError(
            "Near-duplicate CSV count mismatch."
        )

    if len(hash_rows) != near_total:
        raise ValueError(
            "Perceptual hash CSV count mismatch."
        )

    expected_exact_images = exact_summary["totals"][
        "images_in_duplicate_groups"
    ]

    if len(exact_groups) != expected_exact_images:
        raise ValueError(
            "Exact duplicate CSV count mismatch."
        )

    return (
        exact_summary,
        near_summary,
        exact_groups,
        near_pairs,
        hash_rows,
    )


def validate_local_path(path_string):
    """Ensure report paths refer to existing local files."""

    path = (PROJECT_ROOT / path_string).resolve()

    processed_root = (
        PROJECT_ROOT / "data" / "processed"
    ).resolve()

    if not path.is_relative_to(processed_root):
        raise ValueError(
            f"Path outside processed dataset: {path}"
        )

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing dataset file: {path}"
        )

    return path


def build_image_index(hash_rows):
    """Build the image metadata index."""

    image_index = {}

    for row in hash_rows:
        image_path = row["image_path"]

        if image_path in image_index:
            raise ValueError(
                f"Duplicate image index: {image_path}"
            )

        if row["split"] not in SPLITS:
            raise ValueError(
                f"Invalid split: {row['split']}"
            )

        image_file = validate_local_path(
            image_path
        )

        label_file = validate_local_path(
            row["label_path"]
        )

        if image_file.stem != label_file.stem:
            raise ValueError(
                f"Image-label stem mismatch: {image_path}"
            )

        image_index[image_path] = {
            "image_path": image_path,
            "label_path": row["label_path"],
            "dataset": row["dataset"],
            "split": row["split"],
            "sha256": row["sha256"],
            "phash": row["phash"],
        }

    return image_index


def get_split_combination(split_a, split_b):
    ordered = sorted(
        (split_a, split_b),
        key=SPLITS.index,
    )

    return f"{ordered[0]}-{ordered[1]}"


def classify_relationship(first, second):
    same_dataset = (
        first["dataset"] == second["dataset"]
    )

    same_split = (
        first["split"] == second["split"]
    )

    if same_dataset and same_split:
        return "same_split"

    if same_dataset:
        return "cross_split"

    if same_split:
        return "cross_dataset_same_split"

    return "cross_dataset_cross_split"


def get_priority(first, second):
    if first["dataset"] != second["dataset"]:
        return 0

    split_pair = {
        first["split"],
        second["split"],
    }

    if split_pair == {"train", "test"}:
        return 1

    if split_pair == {"train", "valid"}:
        return 2

    if split_pair == {"valid", "test"}:
        return 3

    return 4


def create_candidate(
    pair_id,
    first,
    second,
    candidate_type,
    distance,
):
    if first["image_path"] == second["image_path"]:
        raise ValueError(
            f"Self-comparison detected: {pair_id}"
        )

    priority = get_priority(first, second)

    return {
        "pair_id": pair_id,
        "candidate_type": candidate_type,
        "priority": PRIORITY_NAMES[priority],
        "priority_rank": priority,
        "relationship": classify_relationship(
            first,
            second,
        ),
        "split_combination": get_split_combination(
            first["split"],
            second["split"],
        ),
        "dataset_a": first["dataset"],
        "split_a": first["split"],
        "image_a": first["image_path"],
        "label_a": first["label_path"],
        "dataset_b": second["dataset"],
        "split_b": second["split"],
        "image_b": second["image_path"],
        "label_b": second["label_path"],
        "hamming_distance": distance,
        "review_status": "pending",
        "review_notes": "",
    }


def build_near_candidates(
    near_pairs,
    image_index,
    threshold,
):
    candidates = []

    for row in near_pairs:
        first = image_index[row["image_a"]]
        second = image_index[row["image_b"]]

        distance = int(row["hamming_distance"])

        calculated_distance = (
            int(first["phash"], 16)
            ^ int(second["phash"], 16)
        ).bit_count()

        if distance != calculated_distance:
            raise ValueError(
                f"Hamming distance mismatch: "
                f"{row['pair_id']}"
            )

        if not 0 <= distance <= threshold:
            raise ValueError(
                f"Invalid Hamming distance: "
                f"{row['pair_id']}"
            )

        if first["sha256"] == second["sha256"]:
            raise ValueError(
                f"Exact duplicate in near-duplicate "
                f"report: {row['pair_id']}"
            )

        candidate = create_candidate(
            pair_id=row["pair_id"],
            first=first,
            second=second,
            candidate_type="near_duplicate",
            distance=distance,
        )

        for field in (
            "dataset_a",
            "dataset_b",
            "split_a",
            "split_b",
            "label_a",
            "label_b",
            "relationship",
        ):
            if candidate[field] != row[field]:
                raise ValueError(
                    f"Candidate metadata mismatch: "
                    f"{row['pair_id']} / {field}"
                )

        candidates.append(candidate)

    return candidates


def build_exact_candidates(
    exact_rows,
    image_index,
):
    """Convert exact duplicate groups into image pairs."""

    from itertools import combinations

    grouped_rows = defaultdict(list)

    for row in exact_rows:
        grouped_rows[row["group_id"]].append(row)

    candidates = []

    for group_id, rows in sorted(
        grouped_rows.items()
    ):
        if len(rows) < 2:
            raise ValueError(
                f"Invalid exact duplicate group: "
                f"{group_id}"
            )

        for index, (row_a, row_b) in enumerate(
            combinations(rows, 2),
            start=1,
        ):
            first = image_index[
                row_a["image_path"]
            ]

            second = image_index[
                row_b["image_path"]
            ]

            if (
                first["sha256"]
                != second["sha256"]
                or first["sha256"]
                != row_a["sha256"]
                or second["sha256"]
                != row_b["sha256"]
            ):
                raise ValueError(
                    f"Exact hash mismatch: {group_id}"
                )

            candidates.append(
                create_candidate(
                    pair_id=f"{group_id}-P{index:05d}",
                    first=first,
                    second=second,
                    candidate_type="exact_duplicate",
                    distance=0,
                )
            )

    return candidates


def validate_candidate_pairs(candidates):
    """Reject repeated pairs and repeated pair IDs."""

    seen_pairs = set()
    seen_ids = set()

    for candidate in candidates:
        pair_key = tuple(sorted([
            candidate["image_a"],
            candidate["image_b"],
        ]))

        if pair_key in seen_pairs:
            raise ValueError(
                f"Repeated candidate pair: {pair_key}"
            )

        if candidate["pair_id"] in seen_ids:
            raise ValueError(
                f"Repeated pair ID: "
                f"{candidate['pair_id']}"
            )

        seen_pairs.add(pair_key)
        seen_ids.add(candidate["pair_id"])


def build_candidate_groups(
    candidates,
    image_index,
):
    """Build connected components from candidate pairs."""

    union_find = UnionFind()

    for candidate in candidates:
        union_find.union(
            candidate["image_a"],
            candidate["image_b"],
        )

    members_by_root = defaultdict(list)

    for image_path in sorted(union_find.parent):
        root = union_find.find(image_path)

        members_by_root[root].append(
            image_path
        )

    pairs_by_root = defaultdict(list)

    for candidate in candidates:
        root = union_find.find(
            candidate["image_a"]
        )

        pairs_by_root[root].append(
            candidate
        )

    groups = []
    group_rows = []

    ordered_components = sorted(
        members_by_root.items(),
        key=lambda item: (
            min(
                pair["priority_rank"]
                for pair in pairs_by_root[item[0]]
            ),
            -len(item[1]),
            item[1][0],
        ),
    )

    for index, (root, members) in enumerate(
        ordered_components,
        start=1,
    ):
        group_id = f"GROUP-{index:05d}"

        group_pairs = pairs_by_root[root]

        metadata = [
            image_index[path]
            for path in members
        ]

        datasets = sorted({
            item["dataset"]
            for item in metadata
        })

        splits = sorted(
            {
                item["split"]
                for item in metadata
            },
            key=SPLITS.index,
        )

        highest_priority = min(
            pair["priority_rank"]
            for pair in group_pairs
        )

        leakage_pair_count = sum(
            pair["priority_rank"] < 4
            for pair in group_pairs
        )

        group = {
            "group_id": group_id,
            "image_count": len(members),
            "candidate_pair_count": len(group_pairs),
            "potential_leakage_pair_count": (
                leakage_pair_count
            ),
            "dataset_count": len(datasets),
            "datasets": "|".join(datasets),
            "splits": "|".join(splits),
            "highest_priority": PRIORITY_NAMES[
                highest_priority
            ],
            "contains_cross_split": any(
                pair["relationship"] == "cross_split"
                for pair in group_pairs
            ),
            "contains_cross_dataset": (
                len(datasets) > 1
            ),
        }

        groups.append(group)

        for candidate in group_pairs:
            candidate["group_id"] = group_id

        for item in metadata:
            group_rows.append({
                **group,
                "image_path": item["image_path"],
                "label_path": item["label_path"],
                "dataset": item["dataset"],
                "split": item["split"],
            })

    return groups, group_rows


def prioritize_candidates(candidates):
    """Sort candidate pairs for manual verification."""

    ordered = sorted(
        candidates,
        key=lambda pair: (
            pair["priority_rank"],
            0 if pair["candidate_type"]
            == "exact_duplicate" else 1,
            pair["hamming_distance"],
            pair["group_id"],
            pair["pair_id"],
        ),
    )

    for index, candidate in enumerate(
        ordered,
        start=1,
    ):
        candidate["review_id"] = (
            f"REVIEW-{index:07d}"
        )

    return ordered


def build_summary(
    exact_summary,
    near_summary,
    candidates,
    groups,
    image_index,
):
    priority_counts = Counter()
    relationship_counts = Counter()
    split_counts = Counter()
    dataset_counts = Counter()
    candidate_type_counts = Counter()

    involved_images = set()
    leakage_images = set()

    for candidate in candidates:
        priority_counts[
            candidate["priority"]
        ] += 1

        relationship_counts[
            candidate["relationship"]
        ] += 1

        split_counts[
            candidate["split_combination"]
        ] += 1

        dataset_pair = "|".join(sorted([
            candidate["dataset_a"],
            candidate["dataset_b"],
        ]))

        dataset_counts[dataset_pair] += 1

        candidate_type_counts[
            candidate["candidate_type"]
        ] += 1

        involved_images.update([
            candidate["image_a"],
            candidate["image_b"],
        ])

        if candidate["priority_rank"] < 4:
            leakage_images.update([
                candidate["image_a"],
                candidate["image_b"],
            ])

    potential_leakage_pairs = sum(
        pair["priority_rank"] < 4
        for pair in candidates
    )

    leakage_groups = [
        group
        for group in groups
        if group["potential_leakage_pair_count"] > 0
    ]

    dataset_breakdown = {}

    for dataset in near_summary[
        "requested_datasets"
    ]:
        local_pairs = [
            pair
            for pair in candidates
            if (
                pair["dataset_a"] == dataset
                and pair["dataset_b"] == dataset
            )
        ]

        local_leakage = [
            pair
            for pair in local_pairs
            if pair["priority_rank"] < 4
        ]

        dataset_breakdown[dataset] = {
            "total_images": sum(
                item["dataset"] == dataset
                for item in image_index.values()
            ),
            "internal_candidate_pairs": len(
                local_pairs
            ),
            "same_split_pairs": sum(
                pair["relationship"] == "same_split"
                for pair in local_pairs
            ),
            "cross_split_pairs": len(
                local_leakage
            ),
            "train_test_pairs": sum(
                pair["split_combination"]
                == "train-test"
                for pair in local_leakage
            ),
            "train_valid_pairs": sum(
                pair["split_combination"]
                == "train-valid"
                for pair in local_leakage
            ),
            "valid_test_pairs": sum(
                pair["split_combination"]
                == "valid-test"
                for pair in local_leakage
            ),
            "cross_dataset_pairs_involved": sum(
                (
                    pair["dataset_a"] == dataset
                    or pair["dataset_b"] == dataset
                )
                and pair["dataset_a"]
                != pair["dataset_b"]
                for pair in candidates
            ),
        }

    if sum(priority_counts.values()) != len(candidates):
        raise ValueError(
            "Priority accounting mismatch."
        )

    if sum(
        group["image_count"]
        for group in groups
    ) != len(involved_images):
        raise ValueError(
            "Candidate group image accounting mismatch."
        )

    if sum(
        group["candidate_pair_count"]
        for group in groups
    ) != len(candidates):
        raise ValueError(
            "Candidate group pair accounting mismatch."
        )

    expected_near = near_summary["totals"][
        "near_duplicate_candidate_pairs"
    ]

    if (
        candidate_type_counts["near_duplicate"]
        != expected_near
    ):
        raise ValueError(
            "Near-duplicate candidate count mismatch."
        )

    expected_near_leakage = near_summary["totals"][
        "potential_leakage_candidate_pairs"
    ]

    actual_near_leakage = sum(
        pair["candidate_type"] == "near_duplicate"
        and pair["priority_rank"] < 4
        for pair in candidates
    )

    if actual_near_leakage != expected_near_leakage:
        raise ValueError(
            "Near-duplicate leakage count mismatch."
        )

    return {
        "validation_stage": "M5.5.1",
        "validation_type": (
            "leakage_analysis_and_prioritization"
        ),
        "requested_datasets": near_summary[
            "requested_datasets"
        ],
        "hamming_threshold": near_summary[
            "hamming_threshold"
        ],
        "datasets": dataset_breakdown,
        "totals": {
            "total_images": len(image_index),
            "exact_duplicate_groups": (
                exact_summary["totals"][
                    "duplicate_hash_groups"
                ]
            ),
            "exact_duplicate_pairs": (
                candidate_type_counts[
                    "exact_duplicate"
                ]
            ),
            "near_duplicate_pairs": (
                candidate_type_counts[
                    "near_duplicate"
                ]
            ),
            "total_candidate_pairs": len(candidates),
            "unique_candidate_images": len(
                involved_images
            ),
            "potential_leakage_pairs": (
                potential_leakage_pairs
            ),
            "unique_potential_leakage_images": len(
                leakage_images
            ),
            "same_split_pairs": (
                relationship_counts["same_split"]
            ),
            "cross_split_pairs": (
                relationship_counts["cross_split"]
            ),
            "cross_dataset_pairs": (
                relationship_counts[
                    "cross_dataset_same_split"
                ]
                + relationship_counts[
                    "cross_dataset_cross_split"
                ]
            ),
            "candidate_groups": len(groups),
            "potential_leakage_groups": len(
                leakage_groups
            ),
            "largest_candidate_group": max(
                (
                    group["image_count"]
                    for group in groups
                ),
                default=0,
            ),
        },
        "priority_distribution": {
            name: priority_counts[name]
            for name in PRIORITY_NAMES.values()
        },
        "relationship_distribution": {
            name: relationship_counts[name]
            for name in (
                "same_split",
                "cross_split",
                "cross_dataset_same_split",
                "cross_dataset_cross_split",
            )
        },
        "split_combination_distribution": {
            name: split_counts[name]
            for name in (
                "train-train",
                "train-valid",
                "train-test",
                "valid-valid",
                "valid-test",
                "test-test",
            )
        },
        "dataset_pair_distribution": dict(
            sorted(dataset_counts.items())
        ),
        "manual_review": {
            "total_pending_pairs": len(candidates),
            "priority_review_pairs": (
                potential_leakage_pairs
            ),
            "confirmed_duplicates": 0,
            "rejected_candidates": 0,
            "uncertain_candidates": 0,
            "status": (
                "PENDING"
                if candidates
                else "NO_CANDIDATES"
            ),
        },
        "analysis_status": "COMPLETED",
        "validation_status": (
            "REVIEW_REQUIRED"
            if candidates
            else "PASSED"
        ),
        "dataset_modified": False,
        "duplicates_removed": 0,
        "limitations": [
            (
                "Near-duplicate candidates require "
                "manual visual verification."
            ),
            (
                "Connected components do not prove "
                "transitive visual duplication."
            ),
            (
                "Priority indicates evaluation risk, "
                "not duplication probability."
            ),
            (
                "No images or annotations are removed."
            ),
        ],
    }


def print_summary(summary):
    totals = summary["totals"]

    print("\n" + "=" * 65)
    print("LEAKAGE ANALYSIS SUMMARY")
    print("=" * 65)

    for dataset, statistics in (
        summary["datasets"].items()
    ):
        print(f"\n{dataset.upper()}")

        for key, value in statistics.items():
            print(f"  {key:<32}: {value}")

    print("\n" + "-" * 65)
    print("OVERALL STATISTICS")

    for key, value in totals.items():
        print(f"  {key:<36}: {value}")

    print("\nPRIORITY DISTRIBUTION")

    for key, value in (
        summary["priority_distribution"].items()
    ):
        print(f"  {key:<25}: {value}")

    print("\nSPLIT COMBINATION DISTRIBUTION")

    for key, value in (
        summary[
            "split_combination_distribution"
        ].items()
    ):
        print(f"  {key:<25}: {value}")

    print("\n" + "-" * 65)

    print(
        f"Analysis status   : "
        f"{summary['analysis_status']}"
    )

    print(
        f"Validation status : "
        f"{summary['validation_status']}"
    )

    print(
        f"Manual review     : "
        f"{summary['manual_review']['status']}"
    )

    print(
        f"\nSummary report: "
        f"{relative_path(SUMMARY_PATH)}"
    )

    print(
        f"Review queue: "
        f"{relative_path(QUEUE_PATH)}"
    )

    print(
        f"Candidate groups: "
        f"{relative_path(GROUPS_PATH)}"
    )

    print("Dataset modified: False")
    print("Duplicates removed: 0")
    print("=" * 65)


def main():
    print("=" * 65)
    print("M5.5.1 - LEAKAGE ANALYSIS AND PRIORITIZATION")
    print("=" * 65)

    try:
        print("\nLoading upstream reports...")

        (
            exact_summary,
            near_summary,
            exact_rows,
            near_pairs,
            hash_rows,
        ) = load_reports()

        print("Building image metadata index...")

        image_index = build_image_index(
            hash_rows
        )

        print(
            f"Indexed images: "
            f"{len(image_index)}"
        )

        print("\nAnalyzing exact duplicate groups...")

        exact_candidates = build_exact_candidates(
            exact_rows,
            image_index,
        )

        print(
            f"Exact candidate pairs: "
            f"{len(exact_candidates)}"
        )

        print("\nAnalyzing near-duplicate pairs...")

        near_candidates = build_near_candidates(
            near_pairs,
            image_index,
            near_summary["hamming_threshold"],
        )

        print(
            f"Near candidate pairs: "
            f"{len(near_candidates)}"
        )

        candidates = (
            exact_candidates + near_candidates
        )

        validate_candidate_pairs(candidates)

        print("\nBuilding connected components...")

        groups, group_rows = (
            build_candidate_groups(
                candidates,
                image_index,
            )
        )

        print(
            f"Candidate groups: "
            f"{len(groups)}"
        )

        print("\nPrioritizing review queue...")

        review_queue = prioritize_candidates(
            candidates
        )

        summary = build_summary(
            exact_summary=exact_summary,
            near_summary=near_summary,
            candidates=review_queue,
            groups=groups,
            image_index=image_index,
        )

        REPORT_ROOT.mkdir(
            parents=True,
            exist_ok=True,
        )

        write_csv(
            QUEUE_PATH,
            QUEUE_FIELDS,
            review_queue,
        )

        write_csv(
            GROUPS_PATH,
            GROUP_FIELDS,
            group_rows,
        )

        SUMMARY_PATH.write_text(
            json.dumps(
                summary,
                indent=4,
            ) + "\n",
            encoding="utf-8",
        )

        print_summary(summary)

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        print(f"\nERROR: {error}")
        print("Analysis status: FAILED")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
