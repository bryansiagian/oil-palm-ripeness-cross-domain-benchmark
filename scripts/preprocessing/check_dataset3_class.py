
import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "annotation"
    / "dataset3"
    / "annotation_manifest.csv"
)


def main():
    with MANIFEST_PATH.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        records = list(csv.DictReader(file))

    print("=" * 50)
    print("DATASET 3 - CLASS CHECKER")
    print("=" * 50)

    for split in ("train", "test"):
        split_records = sorted(
            [
                row for row in records
                if row["split"] == split
            ],
            key=lambda row: row["annotation_image"],
        )

        print(f"\n=== {split.upper()} ===\n")

        for row in split_records:
            filename = Path(row["annotation_image"]).name
            class_name = row["source_class"]

            print(f"{filename:<25} : {class_name}")

        ripe = sum(
            row["source_class"] == "Ripe"
            for row in split_records
        )

        unripe = sum(
            row["source_class"] == "Unripe"
            for row in split_records
        )

        print("\nTotal Ripe   :", ripe)
        print("Total Unripe :", unripe)
        print("Total Images :", len(split_records))

    print("\n" + "=" * 50)
    print(f"Total Dataset Images: {len(records)}")
    print("=" * 50)


if __name__ == "__main__":
    main()
