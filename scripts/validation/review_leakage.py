
import csv
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_ROOT = (
    PROJECT_ROOT / "data" / "processed"
).resolve()

REPORT_ROOT = (
    PROJECT_ROOT / "results" / "validation"
)

QUEUE_PATH = (
    REPORT_ROOT / "leakage_review_queue.csv"
)

GROUPS_PATH = (
    REPORT_ROOT / "leakage_candidate_groups.csv"
)

SUMMARY_PATH = (
    REPORT_ROOT / "leakage_analysis_summary.json"
)

DECISIONS_PATH = (
    REPORT_ROOT / "leakage_review_decisions.csv"
)

CLASS_NAMES = {
    0: "Unripe",
    1: "Ripe",
}

CLASS_COLORS = {
    0: "#3B82F6",
    1: "#22C55E",
}

PRIORITIES = [
    "P0_CRITICAL",
    "P1_HIGH",
    "P2_HIGH",
    "P3_MEDIUM",
    "P4_LOW",
]

REVIEW_STATUSES = [
    "pending",
    "confirmed",
    "rejected",
    "uncertain",
]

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


st.set_page_config(
    page_title="Dataset Leakage Reviewer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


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


def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing report: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def resolve_dataset_path(relative_path):
    """Resolve and validate a local dataset path."""

    path = (
        PROJECT_ROOT / relative_path
    ).resolve()

    if not path.is_relative_to(PROCESSED_ROOT):
        raise ValueError(
            f"Invalid dataset path: {path}"
        )

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing dataset file: {path}"
        )

    return path


def build_pair_key(pair):
    """Create a stable key independent of review order."""

    paths = sorted([
        pair["image_a"],
        pair["image_b"],
    ])

    value = "\n".join(paths)

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


@st.cache_data(show_spinner=False)
def calculate_sha256(path_string, modified_time, size):
    """Calculate a file hash using metadata-aware caching."""

    path = Path(path_string)

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def get_file_hash(relative_path):
    path = resolve_dataset_path(relative_path)

    metadata = path.stat()

    return calculate_sha256(
        str(path),
        metadata.st_mtime_ns,
        metadata.st_size,
    )


def load_queue():
    """Load and validate the original review queue."""

    rows = read_csv(QUEUE_PATH)

    summary = read_json(SUMMARY_PATH)

    expected_count = summary["totals"][
        "total_candidate_pairs"
    ]

    if len(rows) != expected_count:
        raise ValueError(
            "Review queue count mismatch."
        )

    seen_keys = set()
    seen_ids = set()

    for row in rows:

        if row["priority"] not in PRIORITIES:
            raise ValueError(
                f"Invalid priority: {row['priority']}"
            )

        if row["review_id"] in seen_ids:
            raise ValueError(
                f"Duplicate review ID: "
                f"{row['review_id']}"
            )

        row["pair_key"] = build_pair_key(row)

        if row["pair_key"] in seen_keys:
            raise ValueError(
                "Duplicate image pair in review queue."
            )

        row["hamming_distance"] = int(
            row["hamming_distance"]
        )

        seen_keys.add(row["pair_key"])
        seen_ids.add(row["review_id"])

    return rows, summary


def load_groups():
    """Index candidate group information."""

    rows = read_csv(GROUPS_PATH)

    groups = {}

    for row in rows:
        group_id = row["group_id"]

        if group_id not in groups:
            groups[group_id] = {
                "group_id": group_id,
                "image_count": int(
                    row["image_count"]
                ),
                "candidate_pair_count": int(
                    row["candidate_pair_count"]
                ),
                "potential_leakage_pair_count": int(
                    row["potential_leakage_pair_count"]
                ),
                "datasets": row["datasets"],
                "splits": row["splits"],
                "members": [],
            }

        groups[group_id]["members"].append({
            "image_path": row["image_path"],
            "label_path": row["label_path"],
            "dataset": row["dataset"],
            "split": row["split"],
        })

    return groups


def load_decisions():
    """Load previously saved review decisions."""

    if not DECISIONS_PATH.exists():
        return {}

    rows = read_csv(DECISIONS_PATH)

    decisions = {}

    for row in rows:
        key = row["pair_key"]

        if key in decisions:
            raise ValueError(
                f"Duplicate decision key: {key}"
            )

        if row["review_status"] not in (
            "confirmed",
            "rejected",
            "uncertain",
        ):
            raise ValueError(
                f"Invalid saved review status: "
                f"{row['review_status']}"
            )

        decisions[key] = row

    return decisions


def write_decisions(decisions):
    """Atomically save review decisions."""

    REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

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
                extrasaction="ignore",
            )

            writer.writeheader()

            writer.writerows(
                sorted(
                    decisions.values(),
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
        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()


def get_review_status(pair, decisions):
    decision = decisions.get(
        pair["pair_key"]
    )

    if decision is None:
        return "pending"

    return decision["review_status"]


def save_decision(
    pair,
    status,
    notes,
    reviewer,
):
    """Save or update one review decision."""

    if status not in (
        "confirmed",
        "rejected",
        "uncertain",
    ):
        raise ValueError(
            f"Invalid review status: {status}"
        )

    if not reviewer.strip():
        raise ValueError(
            "Reviewer name is required."
        )

    decisions = load_decisions()

    decision = {
        "pair_key": pair["pair_key"],
        "review_id": pair["review_id"],
        "pair_id": pair["pair_id"],
        "group_id": pair["group_id"],
        "priority": pair["priority"],
        "candidate_type": pair["candidate_type"],
        "relationship": pair["relationship"],
        "dataset_a": pair["dataset_a"],
        "split_a": pair["split_a"],
        "image_a": pair["image_a"],
        "sha256_a": get_file_hash(
            pair["image_a"]
        ),
        "dataset_b": pair["dataset_b"],
        "split_b": pair["split_b"],
        "image_b": pair["image_b"],
        "sha256_b": get_file_hash(
            pair["image_b"]
        ),
        "hamming_distance": (
            pair["hamming_distance"]
        ),
        "review_status": status,
        "review_notes": notes.strip(),
        "reviewer": reviewer.strip(),
        "reviewed_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    decisions[pair["pair_key"]] = decision

    write_decisions(decisions)


def reset_decision(pair):
    """Return a reviewed pair to pending status."""

    decisions = load_decisions()

    decisions.pop(
        pair["pair_key"],
        None,
    )

    write_decisions(decisions)


def read_annotations(label_path):
    """Read normalized YOLO annotations."""

    annotations = []

    with label_path.open(
        "r",
        encoding="utf-8",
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
                    f"Invalid annotation at "
                    f"{label_path}:{line_number}"
                )

            class_id = int(parts[0])

            if class_id not in CLASS_NAMES:
                raise ValueError(
                    f"Unknown class ID: {class_id}"
                )

            x, y, width, height = map(
                float,
                parts[1:],
            )

            annotations.append({
                "class_id": class_id,
                "x": x,
                "y": y,
                "width": width,
                "height": height,
            })

    return annotations


def load_font(size):
    try:
        return ImageFont.truetype(
            "arial.ttf",
            size,
        )

    except OSError:
        return ImageFont.load_default()


def draw_annotations(image, annotations):
    """Draw bounding boxes on an in-memory image."""

    result = image.copy()

    draw = ImageDraw.Draw(result)

    image_width, image_height = result.size

    line_width = max(
        2,
        round(
            min(image_width, image_height)
            / 250
        ),
    )

    font = load_font(
        max(
            14,
            round(
                min(image_width, image_height)
                / 35
            ),
        )
    )

    for annotation in annotations:

        class_id = annotation["class_id"]

        color = CLASS_COLORS[class_id]

        class_name = CLASS_NAMES[class_id]

        x = annotation["x"]
        y = annotation["y"]

        width = annotation["width"]
        height = annotation["height"]

        x1 = max(
            0,
            round(
                (x - width / 2)
                * image_width
            ),
        )

        y1 = max(
            0,
            round(
                (y - height / 2)
                * image_height
            ),
        )

        x2 = min(
            image_width - 1,
            round(
                (x + width / 2)
                * image_width
            ),
        )

        y2 = min(
            image_height - 1,
            round(
                (y + height / 2)
                * image_height
            ),
        )

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=line_width,
        )

        text_box = draw.textbbox(
            (0, 0),
            class_name,
            font=font,
        )

        text_width = (
            text_box[2] - text_box[0]
        )

        text_height = (
            text_box[3] - text_box[1]
        )

        padding = 4

        label_y = max(
            0,
            y1 - text_height - padding * 2,
        )

        draw.rectangle(
            (
                x1,
                label_y,
                x1 + text_width + padding * 2,
                label_y + text_height + padding * 2,
            ),
            fill=color,
        )

        draw.text(
            (
                x1 + padding,
                label_y + padding - text_box[1],
            ),
            class_name,
            fill="white",
            font=font,
        )

    return result


def prepare_image(
    image_path,
    label_path,
    show_boxes,
    display_size,
):
    """Prepare a preview without modifying source files."""

    source_path = resolve_dataset_path(
        image_path
    )

    annotation_path = resolve_dataset_path(
        label_path
    )

    annotations = read_annotations(
        annotation_path
    )

    with Image.open(source_path) as source:

        # Draw labels in the stored pixel coordinate
        # system before applying EXIF orientation.
        orientation = source.getexif().get(274, 1)

        image = source.convert("RGB")

        original_size = image.size

        if show_boxes:
            image = draw_annotations(
                image,
                annotations,
            )

        orientation_methods = {
            2: Image.Transpose.FLIP_LEFT_RIGHT,
            3: Image.Transpose.ROTATE_180,
            4: Image.Transpose.FLIP_TOP_BOTTOM,
            5: Image.Transpose.TRANSPOSE,
            6: Image.Transpose.ROTATE_270,
            7: Image.Transpose.TRANSVERSE,
            8: Image.Transpose.ROTATE_90,
        }

        if orientation in orientation_methods:
            image = image.transpose(
                orientation_methods[orientation]
            )

        image.thumbnail(
            (display_size, display_size),
            Image.Resampling.LANCZOS,
        )

    class_counts = Counter(
        CLASS_NAMES[item["class_id"]]
        for item in annotations
    )

    return image, original_size, class_counts


def render_image(
    pair,
    side,
    show_boxes,
    display_size,
):
    dataset = pair[f"dataset_{side}"]

    split = pair[f"split_{side}"]

    image_path = pair[f"image_{side}"]

    label_path = pair[f"label_{side}"]

    st.subheader(
        f"{dataset.upper()} / {split.upper()}"
    )

    image, size, class_counts = prepare_image(
        image_path,
        label_path,
        show_boxes,
        display_size,
    )

    st.image(
        image,
        use_container_width=True,
    )

    st.caption(
        Path(image_path).name
    )

    st.write(
        f"Original resolution: "
        f"{size[0]} × {size[1]}"
    )

    first, second = st.columns(2)

    first.metric(
        "Unripe objects",
        class_counts["Unripe"],
    )

    second.metric(
        "Ripe objects",
        class_counts["Ripe"],
    )

    with st.expander("File information"):

        st.code(
            image_path,
            language=None,
        )

        st.code(
            label_path,
            language=None,
        )


def render_progress(queue, decisions):
    """Show overall and priority review progress."""

    all_counts = Counter(
        get_review_status(pair, decisions)
        for pair in queue
    )

    priority_pairs = [
        pair
        for pair in queue
        if pair["priority"] != "P4_LOW"
    ]

    priority_counts = Counter(
        get_review_status(pair, decisions)
        for pair in priority_pairs
    )

    total_priority = len(priority_pairs)

    reviewed_priority = (
        total_priority
        - priority_counts["pending"]
    )

    resolved_priority = (
        priority_counts["confirmed"]
        + priority_counts["rejected"]
    )

    st.subheader("Priority review progress")

    columns = st.columns(5)

    columns[0].metric(
        "Priority pairs",
        total_priority,
    )

    columns[1].metric(
        "Reviewed",
        reviewed_priority,
    )

    columns[2].metric(
        "Confirmed",
        priority_counts["confirmed"],
    )

    columns[3].metric(
        "Rejected",
        priority_counts["rejected"],
    )

    columns[4].metric(
        "Uncertain",
        priority_counts["uncertain"],
    )

    progress = (
        resolved_priority / total_priority
        if total_priority
        else 1.0
    )

    st.progress(progress)

    st.caption(
        f"{resolved_priority:,} of "
        f"{total_priority:,} priority pairs "
        f"resolved ({progress:.1%}). "
        f"Pending: {priority_counts['pending']:,}. "
        f"Uncertain pairs remain unresolved."
    )

    with st.expander("Overall review statistics"):

        columns = st.columns(5)

        columns[0].metric(
            "All candidates",
            len(queue),
        )

        columns[1].metric(
            "Pending",
            all_counts["pending"],
        )

        columns[2].metric(
            "Confirmed",
            all_counts["confirmed"],
        )

        columns[3].metric(
            "Rejected",
            all_counts["rejected"],
        )

        columns[4].metric(
            "Uncertain",
            all_counts["uncertain"],
        )


def filter_queue(queue, decisions):
    """Render sidebar filters and filter candidates."""

    st.sidebar.header("Review settings")

    reviewer = st.sidebar.text_input(
        "Reviewer name",
        placeholder="Enter your name",
        key="reviewer_name",
    )

    scope = st.sidebar.radio(
        "Review scope",
        [
            "Potential leakage only",
            "All candidate pairs",
            "Same-split only",
        ],
    )

    available_datasets = sorted({
        pair["dataset_a"]
        for pair in queue
    } | {
        pair["dataset_b"]
        for pair in queue
    })

    dataset = st.sidebar.selectbox(
        "Dataset",
        ["All datasets"] + available_datasets,
    )

    priorities = st.sidebar.multiselect(
        "Priority",
        PRIORITIES,
        default=PRIORITIES,
    )

    statuses = st.sidebar.multiselect(
        "Review status",
        REVIEW_STATUSES,
        default=["pending", "uncertain"],
    )

    maximum_distance = max(
        (
            pair["hamming_distance"]
            for pair in queue
        ),
        default=0,
    )

    distance_limit = st.sidebar.slider(
        "Maximum Hamming distance",
        min_value=0,
        max_value=max(1, maximum_distance),
        value=maximum_distance,
    )

    show_boxes = st.sidebar.checkbox(
        "Show bounding boxes",
        value=True,
    )

    display_size = st.sidebar.select_slider(
        "Preview resolution",
        options=[640, 960, 1280, 1600],
        value=1280,
    )

    auto_advance = st.sidebar.checkbox(
        "Automatically advance after review",
        value=True,
    )

    search = st.sidebar.text_input(
        "Search pair, group, or filename",
        placeholder="NEAR-0000001",
    ).strip().lower()

    filtered = []

    for pair in queue:

        priority = pair["priority"]

        if (
            scope == "Potential leakage only"
            and priority == "P4_LOW"
        ):
            continue

        if (
            scope == "Same-split only"
            and priority != "P4_LOW"
        ):
            continue

        if (
            dataset != "All datasets"
            and dataset not in (
                pair["dataset_a"],
                pair["dataset_b"],
            )
        ):
            continue

        if priority not in priorities:
            continue

        status = get_review_status(
            pair,
            decisions,
        )

        if status not in statuses:
            continue

        if (
            pair["hamming_distance"]
            > distance_limit
        ):
            continue

        if search:

            searchable = " ".join([
                pair["review_id"],
                pair["pair_id"],
                pair["group_id"],
                pair["image_a"],
                pair["image_b"],
            ]).lower()

            if search not in searchable:
                continue

        filtered.append(pair)

    # Preserve the original priority ordering.
    # Pending pairs come before uncertain pairs
    # to avoid repeatedly reviewing the same pair.
    filtered.sort(
        key=lambda pair: (
            get_review_status(
                pair,
                decisions,
            ) == "uncertain",
            pair["review_id"],
        )
    )

    return {
        "pairs": filtered,
        "reviewer": reviewer,
        "show_boxes": show_boxes,
        "display_size": display_size,
        "auto_advance": auto_advance,
    }


def select_current_pair(pairs):
    """Maintain the current pair across reruns."""

    if not pairs:
        return None, 0

    keys = [
        pair["pair_key"]
        for pair in pairs
    ]

    current_key = st.session_state.get(
        "current_pair_key"
    )

    if current_key not in keys:
        current_key = keys[0]

    current_index = keys.index(
        current_key
    )

    st.session_state[
        "current_pair_key"
    ] = current_key

    return pairs[current_index], current_index


def move_pair(pairs, index):
    if not pairs:
        return

    index = max(
        0,
        min(index, len(pairs) - 1),
    )

    st.session_state[
        "current_pair_key"
    ] = pairs[index]["pair_key"]

    st.rerun()


def render_navigation(pairs, index):
    first, second, third = st.columns(
        [1, 3, 1]
    )

    with first:
        if st.button(
            "Previous",
            disabled=index == 0,
            use_container_width=True,
        ):
            move_pair(
                pairs,
                index - 1,
            )

    with second:

        selected_index = st.number_input(
            "Pair position",
            min_value=1,
            max_value=len(pairs),
            value=index + 1,
            step=1,
            key=(
                f"position_"
                f"{pairs[index]['pair_key']}_"
                f"{len(pairs)}"
            ),
        )

        if st.button(
            "Go to pair",
            use_container_width=True,
        ):
            move_pair(
                pairs,
                int(selected_index) - 1,
            )

    with third:
        if st.button(
            "Next",
            disabled=index == len(pairs) - 1,
            use_container_width=True,
        ):
            move_pair(
                pairs,
                index + 1,
            )


def render_group_information(pair, groups):
    group = groups.get(
        pair["group_id"]
    )

    if group is None:
        st.warning(
            "Candidate group information is missing."
        )
        return

    with st.expander(
        f"Candidate group: {group['group_id']}"
    ):
        columns = st.columns(3)

        columns[0].metric(
            "Images",
            group["image_count"],
        )

        columns[1].metric(
            "Candidate pairs",
            group["candidate_pair_count"],
        )

        columns[2].metric(
            "Potential leakage pairs",
            group["potential_leakage_pair_count"],
        )

        st.write(
            f"Datasets: {group['datasets']}"
        )

        st.write(
            f"Splits: {group['splits']}"
        )

        st.dataframe(
            group["members"],
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Connected components do not prove "
            "that all members are duplicates."
        )


def render_decision_form(
    pair,
    pairs,
    index,
    decisions,
    settings,
):
    """Render review decisions and save results."""

    current = decisions.get(
        pair["pair_key"],
        {},
    )

    current_status = current.get(
        "review_status",
        "pending",
    )

    st.subheader("Review decision")

    st.write(
        f"Current status: "
        f"**{current_status.upper()}**"
    )

    if current:

        st.caption(
            f"Last reviewed by "
            f"{current['reviewer']} "
            f"at {current['reviewed_at']}"
        )

        actual_a = get_file_hash(
            pair["image_a"]
        )

        actual_b = get_file_hash(
            pair["image_b"]
        )

        if (
            actual_a != current["sha256_a"]
            or actual_b != current["sha256_b"]
        ):
            st.error(
                "The image files have changed since "
                "the previous review. Re-review "
                "this pair before using the decision."
            )

    notes = st.text_area(
        "Review notes",
        value=current.get(
            "review_notes",
            "",
        ),
        placeholder=(
            "Describe matching fruit arrangement, "
            "background, camera angle, or "
            "other visual evidence."
        ),
        key=f"notes_{pair['pair_key']}",
    )

    columns = st.columns(3)

    selected_status = None

    with columns[0]:
        if st.button(
            "Confirm duplicate",
            type="primary",
            use_container_width=True,
        ):
            selected_status = "confirmed"

    with columns[1]:
        if st.button(
            "Reject candidate",
            use_container_width=True,
        ):
            selected_status = "rejected"

    with columns[2]:
        if st.button(
            "Mark uncertain",
            use_container_width=True,
        ):
            selected_status = "uncertain"

    if selected_status:

        if not settings["reviewer"].strip():
            st.error(
                "Enter your reviewer name "
                "in the sidebar first."
            )
            return

        if (
            selected_status == "uncertain"
            and not notes.strip()
        ):
            st.error(
                "Provide a reason for uncertainty."
            )
            return

        save_decision(
            pair=pair,
            status=selected_status,
            notes=notes,
            reviewer=settings["reviewer"],
        )

        st.session_state["flash_message"] = (
            f"{pair['review_id']} saved as "
            f"{selected_status.upper()}."
        )

        if settings["auto_advance"]:

            if index + 1 < len(pairs):
                st.session_state[
                    "current_pair_key"
                ] = pairs[index + 1]["pair_key"]

        st.rerun()

    if current_status != "pending":

        if st.button(
            "Reset to pending",
            key=f"reset_{pair['pair_key']}",
        ):
            reset_decision(pair)

            st.session_state["flash_message"] = (
                f"{pair['review_id']} "
                f"reset to pending."
            )

            st.rerun()


def render_review_guidelines():
    with st.sidebar.expander(
        "Review guidelines",
        expanded=False,
    ):
        st.markdown(
            """
**Confirmed**

Same source image, same physical bunch,
or clearly overlapping capture with
strong matching visual evidence.

**Rejected**

Different bunches or scenes that only
have similar perceptual hashes.

**Uncertain**

Insufficient visual evidence to
make a reliable decision.

Do not confirm a pair based solely
on Hamming distance or class labels.
            """
        )

    st.sidebar.caption(
        "Blue bounding box: Unripe"
    )

    st.sidebar.caption(
        "Green bounding box: Ripe"
    )


def main():
    st.title("Dataset Leakage Reviewer")

    st.caption(
        "Oil Palm Ripeness Cross-Domain Benchmark "
        "| M5.5.2 - Visual Review Tool"
    )

    try:
        queue, summary = load_queue()

        groups = load_groups()

        decisions = load_decisions()

        active_keys = {
            pair["pair_key"]
            for pair in queue
        }

        orphaned_decisions = (
            set(decisions) - active_keys
        )

        if orphaned_decisions:
            st.warning(
                f"{len(orphaned_decisions)} saved "
                f"decisions are outside the "
                f"current review queue."
            )

        if "flash_message" in st.session_state:
            st.success(
                st.session_state.pop(
                    "flash_message"
                )
            )

        render_progress(
            queue,
            decisions,
        )

        settings = filter_queue(
            queue,
            decisions,
        )

        render_review_guidelines()

        pairs = settings["pairs"]

        st.divider()

        st.caption(
            f"Datasets: "
            f"{', '.join(summary['requested_datasets'])}"
            f" | Filtered pairs: {len(pairs):,}"
        )

        if not pairs:
            st.info(
                "No candidate pairs match "
                "the current filters."
            )
            return

        pair, index = select_current_pair(
            pairs
        )

        st.header(
            f"{pair['review_id']}"
        )

        st.caption(
            f"Pair {index + 1:,} of "
            f"{len(pairs):,} | "
            f"{pair['pair_id']}"
        )

        columns = st.columns(4)

        columns[0].metric(
            "Priority",
            pair["priority"],
        )

        columns[1].metric(
            "Hamming distance",
            f"{pair['hamming_distance']} / 64",
        )

        columns[2].metric(
            "Hash agreement",
            f"{(1 - pair['hamming_distance'] / 64):.2%}",
        )

        columns[3].metric(
            "Split combination",
            pair["split_combination"],
        )

        st.caption(
            "Hash agreement is not the probability "
            "that two images are duplicates."
        )

        render_navigation(
            pairs,
            index,
        )

        left, right = st.columns(2)

        with left:
            render_image(
                pair=pair,
                side="a",
                show_boxes=settings["show_boxes"],
                display_size=settings["display_size"],
            )

        with right:
            render_image(
                pair=pair,
                side="b",
                show_boxes=settings["show_boxes"],
                display_size=settings["display_size"],
            )

        render_group_information(
            pair,
            groups,
        )

        st.divider()

        render_decision_form(
            pair=pair,
            pairs=pairs,
            index=index,
            decisions=decisions,
            settings=settings,
        )

        st.divider()

        if DECISIONS_PATH.exists():

            st.download_button(
                "Download review decisions",
                data=DECISIONS_PATH.read_bytes(),
                file_name=DECISIONS_PATH.name,
                mime="text/csv",
            )

        st.caption(
            "Review decisions are saved locally. "
            "Source images and annotations "
            "are never modified."
        )

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        st.error(str(error))


if __name__ == "__main__":
    main()
