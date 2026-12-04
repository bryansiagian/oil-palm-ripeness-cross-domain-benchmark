
# Dataset Setup Guide

This repository does not redistribute the original
datasets or complete annotation collections.

Download the datasets from their official sources
and store them locally under `data/raw/`.

## 1. Directory Structure

```text
data/
├── raw/
│   ├── dataset1/
│   │   ├── train/
│   │   ├── valid/
│   │   └── test/
│   ├── dataset2/
│   │   └── yolov8/
│   │       ├── data.yaml
│   │       ├── train/
│   │       ├── valid/
│   │       └── test/
│   └── dataset3/
│       ├── FFBtrain/
│       └── FFBtest/
├── annotation/
│   └── dataset3/
│       ├── train/
│       ├── test/
│       ├── tasks/
│       ├── exports/
│       ├── integrated/
│       ├── integrated_v4/
│       └── split_prepared/
└── processed/
    ├── dataset1/
    ├── dataset2/
    └── dataset3/
```

Original dataset files must remain unchanged.

All generated dataset files are stored separately
from the original raw data.

## 2. Dataset 1 — South Kalimantan Palm Oil Mill

### 2.1. Dataset Source

- Publication: [Scientific Data (2023)](https://www.nature.com/articles/s41597-023-01958-x)
- Data repository: [Science Data Bank](https://doi.org/10.57760/sciencedb.j00001.00713)
- Country: Indonesia
- Domain: Palm oil mill
- Annotation format: YOLO object detection

### 2.2. Download and Extraction

Download the following archives:

- train_rev2.zip
- valid_rev2.zip
- test_rev2.zip

Extract the inner train, valid, and test directories
into `data/raw/dataset1/`.

Do not include the outer archive directory names.

```text
data/raw/dataset1/
├── train/
│   ├── image001.jpg
│   ├── image001.txt
│   └── ...
├── valid/
│   ├── image001.jpg
│   ├── image001.txt
│   └── ...
└── test/
    ├── image001.jpg
    ├── image001.txt
    └── ...
```

Images and corresponding annotation files are
stored in the same directory.

### 2.3. Original Class Mapping

| Class ID | Class Name |
|---:|---|
| 0 | Empty Bunch |
| 1 | Under-ripe |
| 2 | Abnormal FFB |
| 3 | Ripe |
| 4 | Unripe |
| 5 | Over Ripe |

The provisional mapping is documented in
[Dataset 1 Configuration](../configs/dataset1.yaml).

Further confirmation against the original class
definitions is recommended.

### 2.4. Initial Audit Results

| Split | Images | Labels | Objects |
|---|---:|---:|---:|
| Train | 2908 | 2908 | 10140 |
| Valid | 835 | 835 | 3008 |
| Test | 417 | 417 | 1410 |
| Total | 4160 | 4160 | 14558 |

The original publication reports 14559 objects,
while the local audit identifies 14558.

The one-object difference remains unresolved.

### 2.5. Reproduce the Audit

```bash
python scripts/audit_dataset1.py
python scripts/visualize_dataset1.py
```

## 3. Dataset 2 — Central Kalimantan Plantation

### 3.1. Dataset Source

- Publication: [Scientific Data (2025)](https://doi.org/10.1038/s41597-025-05227-x)
- Data repository: [Science Data Bank](https://doi.org/10.57760/SCIENCEDB.12647)
- Country: Indonesia
- Domain: Oil palm plantation
- Annotation format: YOLO object detection

### 3.2. Download and Extraction

Download the `preprocessed-ffb.zip` archive.

Extract the YOLOv8 dataset under
`data/raw/dataset2/yolov8/`.

```text
data/raw/dataset2/yolov8/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Each image must have a corresponding annotation
file with the same filename stem.

### 3.3. Original Class Mapping

| Class ID | Class Name |
|---:|---|
| 0 | Abnormal |
| 1 | Flower |
| 2 | Ripe |
| 3 | Underripe |
| 4 | Unripe |

### 3.4. Initial Audit Results

| Split | Images | Labels | Objects |
|---|---:|---:|---:|
| Train | 10221 | 10221 | 17188 |
| Valid | 1583 | 1583 | 3106 |
| Test | 765 | 765 | 1531 |
| Total | 12569 | 12569 | 21825 |

The initial integrity audit reported zero corrupted
images, zero exact duplicate groups, and zero
exact cross-split duplicate groups.

These findings do not exclude visually similar
images or correlated capture sequences.

The difference of 1934 images between the local
archive and previously reported counts remains unresolved.

See the [Dataset 2 Audit Report](dataset2_audit.md).

### 3.5. Reproduce the Audit

```bash
python scripts/audit_dataset2.py
python scripts/validate_dataset2.py
```

## 4. Dataset 3 — Malaysia Outdoor Plantation

### 4.1. Dataset Source

- Publication: Data in Brief (2024)
- Data repository: [Zenodo](https://zenodo.org/records/11114885)
- Country: Malaysia
- Domain: Outdoor oil palm plantation
- Original annotation format: Image classification
- Processed annotation format: YOLO object detection

### 4.2. Download and Extraction

Download the original dataset from Zenodo.

Preserve its original class-based directory structure.

```text
data/raw/dataset3/
├── FFBtrain/
│   ├── TrainDamaged/
│   ├── TrainEmpty/
│   ├── TrainOverripe/
│   ├── TrainRipe/
│   └── TrainUnripe/
└── FFBtest/
    ├── TestDamaged/
    ├── TestEmpty/
    ├── TestOverripe/
    ├── TestRipe/
    └── TestUnripe/
```

### 4.3. Original Class Distribution

| Class | Train | Test | Total |
|---|---:|---:|---:|
| Damaged | 12 | 3 | 15 |
| Empty | 9 | 3 | 12 |
| Overripe | 60 | 14 | 74 |
| Ripe | 160 | 41 | 201 |
| Unripe | 130 | 34 | 164 |
| Total | 371 | 95 | 466 |

The original dataset does not contain a separate
validation split or bounding-box annotation files.

### 4.4. Initial Audit Results

| Metric | Result |
|---|---:|
| Total images | 466 |
| Valid images | 466 |
| Corrupted images | 0 |
| Unique SHA-256 hashes | 452 |
| Exact duplicate groups | 13 |
| Same-split duplicate groups | 9 |
| Cross-split duplicate groups | 4 |
| Recommended exact duplicate exclusions | 14 |

### 4.5. Annotation Candidate Selection

| Stage | Remaining Images |
|---|---:|
| Original images | 466 |
| After exact file duplicate exclusions | 452 |
| After non-target class exclusions | 354 |
| After additional pixel duplicate exclusions | 352 |

Two additional pixel-level duplicates were identified
during annotation integration.

| Excluded | Retained |
|---|---|
| d3_train_0189.jpg | d3_train_0172.jpg |
| d3_train_0171.jpg | d3_test_0044.jpg |

The cross-split duplicate was resolved by retaining
the original testing sample.

### 4.6. Reproduce the Audit

```bash
python scripts/audit_dataset3.py
python scripts/visualize_dataset3.py
```

### 4.7. Prepare Annotation Candidates

```bash
python -m scripts.preprocessing.prepare_dataset3_annotation
python -m scripts.preprocessing.prepare_dataset3_annotation_tasks
```

The preparation pipeline creates the annotation
manifest and annotation task directories.

```text
data/annotation/dataset3/
├── annotation_manifest.csv
├── classes.txt
├── train/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
└── tasks/
    ├── D3-Train-Pilot/
    ├── D3-Train-Main/
    └── D3-Test/
```

The original raw images remain unchanged.

### 4.8. Obtain Roboflow Annotation Exports

Dataset 3 bounding boxes were manually annotated
using separate Roboflow projects for the original
training and testing partitions.

Exact reproduction requires the following exports:

| Export | Roboflow Version | Images |
|---|---:|---:|
| roboflow_train | 1 | 279 |
| roboflow_test | 1 | 74 |
| roboflow_test_v4 | 4 | 74 |

The initial testing export is required to reproduce
the annotation revision history.

The final testing export is available at:

[Roboflow Test Version 4](https://universe.roboflow.com/bryans-workspace-0mqbi/oil-palm-ripeness-d3-test-i7ce2/dataset/4)

Obtain the other exports from the project annotation
owner, subject to the applicable access permissions.

Store the extracted archives as follows:

```text
data/annotation/dataset3/exports/
├── roboflow_train/
│   ├── data.yaml
│   └── train/
│       ├── images/
│       └── labels/
├── roboflow_test/
│   ├── data.yaml
│   └── train/
│       ├── images/
│       └── labels/
└── roboflow_test_v4/
    ├── data.yaml
    └── train/
        ├── images/
        └── labels/
```

The Roboflow internal split directory does not determine
the final benchmark split assignment.

Each export is assigned according to its original
dataset partition and integration manifest.

### 4.9. Integrate and Validate the Annotations

```bash
python -m scripts.preprocessing.import_dataset3_annotations
python -m scripts.preprocessing.validate_dataset3_annotations
python -m scripts.preprocessing.revise_dataset3_annotations
```

These scripts:

- Verify image identity and orientation.
- Remap class IDs into the benchmark taxonomy.
- Apply documented numerical boundary corrections.
- Exclude confirmed duplicate images.
- Integrate the corrected testing annotation.
- Verify image and annotation integrity.

The revised annotation dataset is stored under:

```text
data/annotation/dataset3/integrated_v4/
```

### 4.10. Complete Visual Annotation Review

Review the generated annotation previews
and confirm that the required visual checks
have been completed.

Only after completing visual review, execute:

```bash
python -m scripts.preprocessing.finalize_dataset3_validation --confirm-visual-review
```

Do not use the confirmation argument to bypass
unresolved visual annotation issues.

### 4.11. Prepare Validation Split

```bash
python -m scripts.preprocessing.prepare_dataset3_validation_split
```

The original training partition is divided
using stratified sampling with random seed 42.

The original testing partition remains independent
from the training and validation subsets.

Output:

```text
data/annotation/dataset3/split_prepared/
```

### 4.12. Dataset 3 Final Distribution

| Split | Images | Unripe Objects | Ripe Objects | Total Objects |
|---|---:|---:|---:|---:|
| Train | 222 | 103 | 128 | 231 |
| Valid | 56 | 26 | 32 | 58 |
| Test | 74 | 34 | 40 | 74 |
| Total | 352 | 163 | 200 | 363 |

See the [Dataset 3 Preprocessing Report](dataset3_preprocessing_report.md)
for the complete annotation methodology.

## 5. Unified Class Taxonomy

The benchmark adopts a strict class intersection strategy.

| Target ID | Class Name |
|---:|---|
| 0 | Unripe |
| 1 | Ripe |

### Original-to-Target Mapping

| Dataset | Original Class | Original ID | Target ID |
|---|---|---|---:|
| Dataset 1 | Unripe | 4 | 0 |
| Dataset 1 | Ripe | 3 | 1 |
| Dataset 2 | Unripe | 4 | 0 |
| Dataset 2 | Ripe | 2 | 1 |
| Dataset 3 | Unripe | Directory label | 0 |
| Dataset 3 | Ripe | Directory label | 1 |

Underripe and Overripe remain excluded.

See:

- [Class Mapping Configuration](../configs/class_mapping.yaml)
- [Class Harmonization](class_harmonization.md)

## 6. Preprocessing Policy

1. Preserve the original raw datasets.
2. Apply the shared target class taxonomy.
3. Remove annotations belonging to non-target classes.
4. Exclude images containing no target objects.
5. Retain images containing at least one target object.
6. Preserve valid bounding-box coordinates.
7. Document numerical corrections and annotation revisions.
8. Preserve original split membership where possible.
9. Prepare a separate validation split for Dataset 3.
10. Record exclusions and integrity checks.
11. Store standardized datasets under `data/processed/`.

Non-target objects may remain visible in retained
images and are treated as background.

Excluding non-target-only images limits the evaluation
of false-positive behavior on those scenes.

## 7. Processed Dataset Setup

### 7.1. Install Dependencies

```bash
python -m pip install pillow pandas pyyaml ImageHash
```

Execute all commands from the repository root.

### 7.2. Dataset 1 Preprocessing

```bash
python -m scripts.preprocessing.preprocess_dataset1
```

Input: `data/raw/dataset1/`

Output: `data/processed/dataset1/`

| Split | Original Images | Retained Images | Objects |
|---|---:|---:|---:|
| Train | 2908 | 2046 | 4147 |
| Valid | 835 | 578 | 1227 |
| Test | 417 | 265 | 512 |
| Total | 4160 | 2889 | 5886 |

### 7.3. Dataset 2 Preprocessing

```bash
python -m scripts.preprocessing.preprocess_dataset2
```

Input: `data/raw/dataset2/yolov8/`

Output: `data/processed/dataset2/`

| Split | Original Images | Retained Images | Objects |
|---|---:|---:|---:|
| Train | 10221 | 6080 | 9108 |
| Valid | 1583 | 1337 | 2232 |
| Test | 765 | 647 | 1029 |
| Total | 12569 | 8064 | 12369 |

### 7.4. Dataset 3 Preprocessing

After completing annotation and split preparation:

```bash
python -m scripts.preprocessing.preprocess_dataset3
```

Input: `data/annotation/dataset3/split_prepared/`

Output: `data/processed/dataset3/`

| Split | Input Images | Retained Images | Objects |
|---|---:|---:|---:|
| Train | 222 | 222 | 231 |
| Valid | 56 | 56 | 58 |
| Test | 74 | 74 | 74 |
| Total | 352 | 352 | 363 |

All validated images and bounding boxes are preserved
during the final Dataset 3 preprocessing stage.

The 100% retention rate applies to the split-prepared
input, not the original raw dataset.

## 8. Standardized Dataset Format

Each processed dataset uses the following structure:

```text
dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

YOLO annotation format:

```text
<class_id> <x_center> <y_center> <width> <height>
```

Coordinates are normalized relative to image dimensions.

Each annotation row represents one object.

The generated configuration is:

```yaml
train: train/images
val: valid/images
test: test/images
nc: 2
names:
  0: Unripe
  1: Ripe
```

Dataset paths must be resolved relative to the correct
dataset root during model integration.

## 9. Combined Dataset Statistics

### 9.1. Image Distribution

| Dataset | Train | Valid | Test | Total |
|---|---:|---:|---:|---:|
| Dataset 1 | 2046 | 578 | 265 | 2889 |
| Dataset 2 | 6080 | 1337 | 647 | 8064 |
| Dataset 3 | 222 | 56 | 74 | 352 |
| Total | 8348 | 1971 | 986 | 11305 |

### 9.2. Object Distribution

| Dataset | Unripe | Ripe | Total |
|---|---:|---:|---:|
| Dataset 1 | 2913 | 2973 | 5886 |
| Dataset 2 | 9062 | 3307 | 12369 |
| Dataset 3 | 163 | 200 | 363 |
| Total | 12138 | 6480 | 18618 |

These statistics represent the provisional datasets
before final leakage mitigation.

See [Combined Dataset Statistics](combined_dataset_statistics.md)
for additional analysis.

## 10. Reproducing the Pipeline

Dataset files are not tracked by Git.

Each team member must obtain the original datasets
and required Dataset 3 annotation exports.

The preprocessing scripts intentionally refuse to
overwrite existing output directories or summary reports.

Before rerunning any preprocessing stage:

1. Back up the existing output directory.
2. Back up its corresponding summary report.
3. Preserve the exact annotation export versions.
4. Execute the required pipeline stages in order.
5. Compare generated statistics against the tracked reports.
6. Investigate any differences before model training.

For Dataset 3, locally generated manifests and annotation
workspaces are required between pipeline stages.

## 11. Model Compatibility

The standardized datasets will support:

- RF-DETR.
- YOLO11.
- YOLOv8.

YOLO models use YOLO-format annotations.

RF-DETR will use its required annotation format,
generated from the same harmonized dataset.

Annotation conversion must preserve image membership,
semantic class mapping, bounding-box geometry,
and experimental split assignments.

## 12. Dataset Preparation Status

| Task | Status |
|---|---|
| Original dataset audits | Completed |
| Unified class taxonomy | Completed |
| Dataset 1 preprocessing | Completed |
| Dataset 2 preprocessing | Completed |
| Dataset 3 annotation | Completed |
| Dataset 3 annotation revision | Completed |
| Dataset 3 annotation validation | Completed |
| Dataset 3 split preparation | Completed |
| Dataset 3 preprocessing | Completed |
| Final duplicate and leakage mitigation | Pending |
| Final dataset validation | Pending |
| Annotation format conversion | Pending |
| Experimental split preparation | Pending |

Initial preprocessing and annotation validation
do not establish that all datasets are free from leakage.

Final benchmark training requires completion
of the remaining validation stages.

## 13. Git Tracking

The following directories must remain outside Git:

```gitignore
data/raw/
data/annotation/
data/processed/
```

Track the following project components:

- Dataset configurations.
- Audit scripts.
- Preprocessing scripts.
- Validation scripts.
- Documentation.
- Selected reports and visualization samples.
- Experimental configurations.
- Benchmark result summaries.

Do not commit full image collections, annotation
collections, dataset archives, or model weights.

All datasets and derived annotations must be handled
according to their applicable licenses.
git add docs/dataset_setup.md