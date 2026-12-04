
# Dataset Preprocessing Report

## 1. Objective

The preprocessing stage harmonizes three public oil
palm datasets into a shared two-class object
detection taxonomy.

The pipeline establishes consistent semantic class
definitions, YOLO annotation formats, and directory
structures for cross-domain benchmark experiments.

Dataset 1 and Dataset 2 originally provide object
detection annotations.

Dataset 3 originally provides image-level labels
and has been converted into object detection
through manual bounding-box annotation.

## 2. Unified Class Taxonomy

| Target ID | Class Name |
|---:|---|
| 0 | Unripe |
| 1 | Ripe |

The benchmark adopts a strict class intersection strategy
defined in `configs/class_mapping.yaml`.

### 2.1. Dataset 1 Mapping

| Original ID | Original Class | Target ID |
|---:|---|---|
| 0 | Empty Bunch | Excluded |
| 1 | Under-ripe | Excluded |
| 2 | Abnormal FFB | Excluded |
| 3 | Ripe | 1 |
| 4 | Unripe | 0 |
| 5 | Over Ripe | Excluded |

The original Dataset 1 mapping remains subject
to confirmation against authoritative metadata.

### 2.2. Dataset 2 Mapping

| Original ID | Original Class | Target ID |
|---:|---|---|
| 0 | Abnormal | Excluded |
| 1 | Flower | Excluded |
| 2 | Ripe | 1 |
| 3 | Underripe | Excluded |
| 4 | Unripe | 0 |

### 2.3. Dataset 3 Mapping

| Original Class | Target ID |
|---|---|
| Damaged | Excluded |
| Empty | Excluded |
| Overripe | Excluded |
| Ripe | 1 |
| Unripe | 0 |

Dataset 3 image-level labels were used as reference
information during manual object annotation.

Roboflow export class IDs were remapped into
the benchmark taxonomy during integration.

## 3. Preprocessing Methodology

### 3.1. Dataset 1 and Dataset 2

The shared preprocessing pipeline performs:

1. Loading the class mapping configuration.
2. Collecting image and annotation files.
3. Verifying image-label correspondence.
4. Validating image integrity.
5. Validating YOLO annotation fields.
6. Removing non-target annotations.
7. Remapping retained class IDs.
8. Excluding images without target objects.
9. Retaining images containing target objects.
10. Generating standardized images and annotations.
11. Generating dataset configurations and reports.

Original bounding-box coordinates and source split
membership are preserved for retained images.

### 3.2. Dataset 3

Dataset 3 requires an additional annotation pipeline:

1. Audit the original classification dataset.
2. Identify exact file duplicate groups.
3. Select eligible target-class images.
4. Prepare manual annotation tasks.
5. Annotate fresh fruit bunch bounding boxes.
6. Export YOLO detection annotations.
7. Verify image identity and orientation.
8. Remap annotation class IDs.
9. Correct minor numerical bounding-box overflow.
10. Exclude additional confirmed pixel-level duplicates.
11. Validate annotation integrity.
12. Correct identified annotation issues.
13. Prepare a stratified validation split.
14. Generate the standardized processed dataset.

The final Dataset 3 preprocessing stage preserves
all validated image and annotation bytes.

Raw dataset files remain unchanged.

## 4. Implementation

| File | Description |
|---|---|
| common.py | Shared Dataset 1 and Dataset 2 preprocessing functions |
| preprocess_dataset1.py | Dataset 1 preprocessing |
| preprocess_dataset2.py | Dataset 2 preprocessing |
| prepare_dataset3_annotation.py | Dataset 3 annotation candidate preparation |
| prepare_dataset3_annotation_tasks.py | Annotation task preparation |
| check_dataset3_class.py | Source class reference utility |
| import_dataset3_annotations.py | Annotation export integration |
| validate_dataset3_annotations.py | Initial annotation validation |
| revise_dataset3_annotations.py | Annotation correction integration |
| finalize_dataset3_validation.py | Final annotation validation |
| prepare_dataset3_validation_split.py | Stratified split preparation |
| preprocess_dataset3.py | Standardized Dataset 3 preprocessing |

All listed files are located under:

```text
scripts/preprocessing/
```

## 5. Dataset 1 Results

### 5.1. Image Distribution

| Split | Original | Retained | Excluded |
|---|---:|---:|---:|
| Train | 2908 | 2046 | 862 |
| Valid | 835 | 578 | 257 |
| Test | 417 | 265 | 152 |
| Total | 4160 | 2889 | 1271 |

Image retention rate: 69.45%.

### 5.2. Object Distribution

| Split | Original | Retained | Removed |
|---|---:|---:|---:|
| Train | 10140 | 4147 | 5993 |
| Valid | 3008 | 1227 | 1781 |
| Test | 1410 | 512 | 898 |
| Total | 14558 | 5886 | 8672 |

Object retention rate: 40.43%.

### 5.3. Target Class Distribution

| Split | Unripe | Ripe | Total |
|---|---:|---:|---:|
| Train | 2005 | 2142 | 4147 |
| Valid | 642 | 585 | 1227 |
| Test | 266 | 246 | 512 |
| Total | 2913 | 2973 | 5886 |

### 5.4. Images per Target Class

| Split | Unripe | Ripe |
|---|---:|---:|
| Train | 776 | 1361 |
| Valid | 247 | 352 |
| Test | 107 | 167 |
| Total | 1130 | 1880 |

Image counts per class may overlap because one
image can contain objects from both target classes.

### 5.5. Mixed-Class Images

A total of 1903 retained images originally contained
both target and non-target objects.

Non-target annotations were removed while the
corresponding images were preserved.

## 6. Dataset 2 Results

### 6.1. Image Distribution

| Split | Original | Retained | Excluded |
|---|---:|---:|---:|
| Train | 10221 | 6080 | 4141 |
| Valid | 1583 | 1337 | 246 |
| Test | 765 | 647 | 118 |
| Total | 12569 | 8064 | 4505 |

Image retention rate: 64.16%.

### 6.2. Object Distribution

| Split | Original | Retained | Removed |
|---|---:|---:|---:|
| Train | 17188 | 9108 | 8080 |
| Valid | 3106 | 2232 | 874 |
| Test | 1531 | 1029 | 502 |
| Total | 21825 | 12369 | 9456 |

Object retention rate: 56.67%.

### 6.3. Target Class Distribution

| Split | Unripe | Ripe | Total |
|---|---:|---:|---:|
| Train | 6439 | 2669 | 9108 |
| Valid | 1789 | 443 | 2232 |
| Test | 834 | 195 | 1029 |
| Total | 9062 | 3307 | 12369 |

### 6.4. Images per Target Class

| Split | Unripe | Ripe |
|---|---:|---:|
| Train | 4976 | 2653 |
| Valid | 1199 | 443 |
| Test | 569 | 194 |
| Total | 6744 | 3290 |

Image counts per class may overlap.

### 6.5. Mixed-Class Images

A total of 4747 retained images originally contained
both target and non-target objects.

The same filtering policy used for Dataset 1
was applied to Dataset 2.

## 7. Dataset 3 Results

### 7.1. Original Image Accounting

| Stage | Images |
|---|---:|
| Original classification dataset | 466 |
| After exact file duplicate exclusions | 452 |
| After non-target class exclusions | 354 |
| After additional pixel duplicate exclusions | 352 |

Raw-to-processed image retention rate: 75.54%.

A total of 114 original images were excluded
through duplicate handling and non-target filtering.

### 7.2. Annotation Integration

| Metric | Result |
|---|---:|
| Initial annotation exports | 353 images |
| Initial exported objects | 364 |
| Integrated images | 352 |
| Integrated objects | 363 |
| Numerically clipped bounding boxes | 8 |
| Additional pixel duplicate exclusions | 2 |

One additional duplicate was excluded before export.

The other duplicate was excluded during integration
to preserve the independence of the testing partition.

### 7.3. Annotation Revision

One testing annotation required class correction
and bounding-box adjustment.

| Attribute | Value |
|---|---|
| Filename | d3_test_0040.jpg |
| Previous class | Unripe |
| Revised class | Ripe |
| Revised Roboflow version | 4 |

The revision pipeline verified that no unexpected
annotation changes occurred.

### 7.4. Image Distribution

| Split | Unripe | Ripe | Total |
|---|---:|---:|---:|
| Train | 97 | 125 | 222 |
| Valid | 24 | 32 | 56 |
| Test | 34 | 40 | 74 |
| Total | 155 | 197 | 352 |

The validation subset was prepared using stratified
sampling with random seed 42.

The retained original testing partition was preserved.

### 7.5. Target Object Distribution

| Split | Unripe | Ripe | Total |
|---|---:|---:|---:|
| Train | 103 | 128 | 231 |
| Valid | 26 | 32 | 58 |
| Test | 34 | 40 | 74 |
| Total | 163 | 200 | 363 |

### 7.6. Final Preprocessing

| Metric | Result |
|---|---:|
| Input images | 352 |
| Retained images | 352 |
| Input objects | 363 |
| Retained objects | 363 |
| Excluded images | 0 |
| Removed objects | 0 |
| Input image retention rate | 100% |
| Input object retention rate | 100% |

Retention rates in this section refer to the
validated and split-prepared input.

They do not describe retention from the raw
classification dataset.

See the [Dataset 3 Preprocessing Report](dataset3_preprocessing_report.md)
for the detailed annotation and validation methodology.

## 8. Combined Preprocessing Results

### 8.1. Overall Image Statistics

| Metric | Dataset 1 | Dataset 2 | Dataset 3 | Total |
|---|---:|---:|---:|---:|
| Original images | 4160 | 12569 | 466 | 17195 |
| Retained images | 2889 | 8064 | 352 | 11305 |
| Excluded images | 1271 | 4505 | 114 | 5890 |

The overall raw-to-processed image retention
rate is approximately 65.75%.

### 8.2. Object Accounting

| Metric | Dataset 1 | Dataset 2 | Dataset 3 |
|---|---:|---:|---:|
| Original annotated objects | 14558 | 21825 | N/A |
| Retained objects | 5886 | 12369 | 363 |
| Removed original objects | 8672 | 9456 | N/A |

Dataset 3 original object counts are unavailable
because the raw dataset does not contain
bounding-box annotations.

Dataset 1 and Dataset 2 retain 18255 objects
from 36383 original object annotations.

Dataset 3 contributes 363 manually prepared
bounding-box annotations after integration.

The combined dataset contains 18618 objects.

A raw-to-processed object retention rate across all
three datasets is not applicable.

### 8.3. Combined Split Distribution

| Split | Images | Unripe | Ripe | Objects |
|---|---:|---:|---:|---:|
| Train | 8348 | 8547 | 4939 | 13486 |
| Valid | 1971 | 2457 | 1060 | 3517 |
| Test | 986 | 1134 | 481 | 1615 |
| Total | 11305 | 12138 | 6480 | 18618 |

### 8.4. Combined Class Distribution

| Dataset | Unripe | Ripe | Total |
|---|---:|---:|---:|
| Dataset 1 | 2913 | 2973 | 5886 |
| Dataset 2 | 9062 | 3307 | 12369 |
| Dataset 3 | 163 | 200 | 363 |
| Total | 12138 | 6480 | 18618 |

These statistics summarize the datasets without
physically merging their samples or changing
their individual domain identities.

## 9. Class and Domain Distribution Analysis

Dataset 1 has a relatively balanced object class
distribution.

Dataset 2 contains substantially more Unripe
objects than Ripe objects.

Dataset 3 contains more Ripe objects than Unripe
objects and is considerably smaller than the other
two datasets.

| Dataset | Images | Image Contribution |
|---|---:|---:|
| Dataset 1 | 2889 | 25.56% |
| Dataset 2 | 8064 | 71.33% |
| Dataset 3 | 352 | 3.11% |

Dataset 2 contributes the majority of benchmark
samples.

The overall object class distribution is:

| Class | Objects | Contribution |
|---|---:|---:|
| Unripe | 12138 | 65.20% |
| Ripe | 6480 | 34.80% |

Class imbalance and domain size differences
must be considered when interpreting pooled
evaluation metrics.

Per-class and per-domain results should be
reported alongside aggregate detection performance.

No class balancing or additional augmentation
was performed during standardized preprocessing.

## 10. Output Directory Structure

```text
data/processed/
├── dataset1/
├── dataset2/
└── dataset3/
```

Every dataset contains:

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

Dataset configuration:

```yaml
train: train/images
val: valid/images
test: test/images
nc: 2
names:
  0: Unripe
  1: Ripe
```

Processed dataset files are excluded from Git tracking.

## 11. Reproduction

Install the dependencies:

```bash
python -m pip install pillow pandas pyyaml ImageHash
```

Execute Dataset 1 and Dataset 2 preprocessing:

```bash
python -m scripts.preprocessing.preprocess_dataset1
python -m scripts.preprocessing.preprocess_dataset2
```

Dataset 3 requires the complete annotation
preparation, integration, revision, and validation
pipeline described in its dedicated report.

After preparing Dataset 3 splits:

```bash
python -m scripts.preprocessing.preprocess_dataset3
```

Existing output directories and summary reports
must be backed up before reproducing the pipeline.

Exact reproduction of Dataset 3 requires access
to the corresponding Roboflow annotation exports.

## 12. Generated Reports

Preprocessing reports:

- `results/preprocessing/dataset1_summary.json`
- `results/preprocessing/dataset2_summary.json`
- `results/preprocessing/dataset3_summary.json`

Additional Dataset 3 reports:

- `dataset3_annotation_preparation_summary.json`
- `dataset3_annotation_tasks_summary.json`
- `dataset3_annotation_integration_summary.json`
- `dataset3_annotation_validation_summary.json`
- `dataset3_annotation_revision_v4_summary.json`
- `dataset3_annotation_final_validation_summary.json`
- `dataset3_validation_split_summary.json`

These reports document:

- Dataset image and object distributions.
- Class mapping and exclusion policies.
- Annotation integration and corrections.
- Image and annotation integrity checks.
- Validation split assignments.
- Preprocessing statistics.

## 13. Limitations

The preprocessing stage does not establish that
the datasets are entirely free from data leakage.

Near-duplicate and correlated-image leakage
checks must be completed before final benchmark
experiments.

Non-target objects may remain visible in retained
images without corresponding annotations.

These objects are treated as background under
the shared two-class taxonomy.

Removing images containing only non-target
objects limits the evaluation of false positives.

Dataset 3 introduces potential annotation
subjectivity through manual bounding-box creation.

The three datasets have different annotation
criteria, capture conditions, and class distributions.

Dataset 3 annotation exports may differ in
orientation and JPEG encoding from the originals.

All current dataset counts and split assignments
remain provisional until leakage mitigation
has been completed.

## 14. Status

Dataset 1, Dataset 2, and Dataset 3 preprocessing
have been completed.

The harmonized datasets contain 11305 images
and 18618 bounding-box annotations.

All three datasets use a shared two-class YOLO
detection format.

They are ready for further dataset validation
and preliminary model integration.

Final benchmark training remains conditional
on leakage mitigation, annotation format conversion,
experimental split preparation, and final validation.
