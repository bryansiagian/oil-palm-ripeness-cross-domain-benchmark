
# Dataset 3 Annotation and Preprocessing Report

## 1. Objective

Dataset 3 extends the oil palm ripeness cross-domain
benchmark to the Malaysian outdoor plantation domain.

The original dataset provides image-level classification
labels rather than object detection annotations.

This stage converts Dataset 3 into a standardized
two-class object detection dataset compatible with
the shared benchmark taxonomy.

## 2. Dataset Source

- Publication: Data in Brief (2024)
- Repository: https://zenodo.org/records/11114885
- Country: Malaysia
- Domain: Outdoor oil palm plantation
- Original annotation format: Image classification
- Processed annotation format: YOLO object detection

## 3. Original Dataset Statistics

| Class | Train | Test | Total |
|---|---:|---:|---:|
| Damaged | 12 | 3 | 15 |
| Empty | 9 | 3 | 12 |
| Overripe | 60 | 14 | 74 |
| Ripe | 160 | 41 | 201 |
| Unripe | 130 | 34 | 164 |
| Total | 371 | 95 | 466 |

The original dataset does not provide a validation split.

## 4. Class Harmonization

The benchmark adopts a strict class intersection strategy.

| Original Class | Target Class ID | Policy |
|---|---:|---|
| Damaged | N/A | Excluded |
| Empty | N/A | Excluded |
| Overripe | N/A | Excluded |
| Unripe | 0 | Retained |
| Ripe | 1 | Retained |

Original image-level labels are treated as reference
labels during manual bounding-box annotation.

## 5. Duplicate Handling

The initial SHA-256 audit identified 13 duplicate groups
and recommended 14 file exclusions.

After removing exact file duplicates and non-target
classes, 354 target-class annotation candidates remained.

Two additional pixel-level duplicates were identified
during annotation integration.

| Excluded Image | Retained Image | Duplicate Type |
|---|---|---|
| d3_train_0189.jpg | d3_train_0172.jpg | Same-split |
| d3_train_0171.jpg | d3_test_0044.jpg | Cross-split |

The original testing image was prioritized when
resolving the cross-split duplicate.

All original raw images remain unchanged.

### 5.1. Dataset Accounting

| Stage | Remaining Images |
|---|---:|
| Original dataset | 466 |
| After exact file duplicate exclusions | 452 |
| After non-target class exclusions | 354 |
| After additional pixel duplicate exclusions | 352 |

Overall raw-to-processed image retention is 75.54%.

## 6. Bounding-Box Annotation

Bounding-box annotations were manually prepared
using Roboflow.

Separate annotation projects were used for the
original training and testing splits.

The annotation guidelines required:

- Annotating visible fresh fruit bunches.
- Using bounding boxes around complete visible objects.
- Assigning Unripe or Ripe classes.
- Avoiding annotations of individual fruits.
- Preserving the original testing split.
- Reviewing ambiguous annotations.

### 6.1. Annotation Export

| Split | Roboflow Version | Exported Images |
|---|---:|---:|
| Train | 1 | 279 |
| Test | 4 | 74 |

Annotations were exported in YOLOv8 detection format.

The exported class mapping was converted into the
benchmark taxonomy:

| Roboflow ID | Class | Benchmark ID |
|---|---|---|
| 0 | Ripe | 1 |
| 1 | Unripe | 0 |

### 6.2. Image Orientation

Roboflow exports were inspected against the original
images using image dimensions and perceptual hashes.

| Transformation | Exported Images |
|---|---:|
| Identity | 190 |
| Rotate 90 degrees | 79 |
| Rotate 180 degrees | 71 |
| Rotate 270 degrees | 13 |
| Total | 353 |

These statistics describe the initial annotation exports
before the additional cross-split exclusion.

Exported images were retained together with their
corresponding bounding-box annotations to preserve
annotation geometry.

All inspected images had matching dimensions after
their identified transformations.

Perceptual hash similarity supported image identity
verification but was not treated as definitive proof
of geometric equivalence.

### 6.3. Numerical Bounding-Box Corrections

Eight bounding boxes contained minor numerical
boundary overflows.

These bounding boxes were corrected using boundary
clipping.

The maximum permitted clipping overflow was 0.0001
in normalized coordinates.

No bounding boxes were removed during clipping.

## 7. Annotation Revision

Initial annotation validation identified one class
inconsistency in the testing split.

| Attribute | Value |
|---|---|
| Image | d3_test_0040.jpg |
| Source class | Ripe |
| Initial annotation | Unripe |
| Revised annotation | Ripe |
| Bounding box | Adjusted |
| Final Roboflow test version | 4 |

The revised export was checked to ensure that:

- All 74 testing images remained available.
- Image dimensions and pixel content were preserved.
- No unexpected annotation changes occurred.
- The corrected annotation used the intended class.
- The revised bounding box remained valid.

### 7.1. Revision Results

| Metric | Before | After |
|---|---:|---:|
| Images | 352 | 352 |
| Objects | 363 | 363 |
| Unripe objects | 164 | 163 |
| Ripe objects | 199 | 200 |
| Class inconsistencies | 1 | 0 |

## 8. Annotation Validation

The annotation validation process included:

1. Image-label correspondence verification.
2. Image integrity verification.
3. SHA-256 file integrity verification.
4. Bounding-box coordinate validation.
5. Class ID validation.
6. Duplicate bounding-box detection.
7. Pixel-level duplicate detection.
8. Source class consistency analysis.
9. Manual visual annotation review.

### 8.1. Technical Validation Results

| Metric | Result |
|---|---:|
| Valid images | 352 |
| Valid labels | 352 |
| Valid objects | 363 |
| Missing labels | 0 |
| Orphan labels | 0 |
| Corrupted images | 0 |
| Invalid bounding boxes | 0 |
| Duplicate bounding boxes | 0 |
| Class inconsistencies | 0 |
| Exact file duplicate groups | 0 |
| Pixel-level duplicate groups | 0 |

Technical validation status: PASSED.

## 9. Validation Split Preparation

The original training partition was divided into
training and validation subsets.

| Configuration | Value |
|---|---|
| Split method | Stratified random split |
| Training ratio | 80% |
| Validation ratio | 20% |
| Random seed | 42 |
| Stratification | Image-level source class |
| Original test split | Preserved |

### 9.1. Image Distribution

| Split | Unripe | Ripe | Total |
|---|---:|---:|---:|
| Train | 97 | 125 | 222 |
| Valid | 24 | 32 | 56 |
| Test | 34 | 40 | 74 |
| Total | 155 | 197 | 352 |

### 9.2. Object Distribution

| Split | Unripe | Ripe | Total |
|---|---:|---:|---:|
| Train | 103 | 128 | 231 |
| Valid | 26 | 32 | 58 |
| Test | 34 | 40 | 74 |
| Total | 163 | 200 | 363 |

The split assignments remain provisional until
near-duplicate leakage mitigation is completed.

## 10. Standardized Preprocessing

The final preprocessing stage preserves the validated
images, annotations, class IDs, and split assignments.

No additional class remapping, image resizing, or
augmentation is applied.

### 10.1. Output Directory

```text
data/processed/dataset3/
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

### 10.2. Dataset Configuration

```yaml
train: train/images
val: valid/images
test: test/images
nc: 2
names:
  0: Unripe
  1: Ripe
```

### 10.3. Preprocessing Results

| Metric | Result |
|---|---:|
| Input images | 352 |
| Retained images | 352 |
| Input objects | 363 |
| Retained objects | 363 |
| Excluded images | 0 |
| Removed objects | 0 |
| Image retention rate | 100% |
| Object retention rate | 100% |

Retention rates in this section refer to the
validated and split-prepared input dataset,
not the original raw dataset.

## 11. Reproduction Pipeline

Install the preprocessing dependencies:

```bash
python -m pip install pillow pyyaml ImageHash
```

Run the Dataset 3 audit and annotation preparation:

```bash
python scripts/audit_dataset3.py
python -m scripts.preprocessing.prepare_dataset3_annotation
python -m scripts.preprocessing.prepare_dataset3_annotation_tasks
```

Manual bounding-box annotation and Roboflow
exports must be available before integration.

Required export directories:

```text
data/annotation/dataset3/exports/
├── roboflow_train/
├── roboflow_test/
└── roboflow_test_v4/
```

Integrate and validate the annotations:

```bash
python -m scripts.preprocessing.import_dataset3_annotations
python -m scripts.preprocessing.validate_dataset3_annotations
python -m scripts.preprocessing.revise_dataset3_annotations
```

After completing the required visual review:

```bash
python -m scripts.preprocessing.finalize_dataset3_validation --confirm-visual-review
```

Prepare the dataset splits and standardized output:

```bash
python -m scripts.preprocessing.prepare_dataset3_validation_split
python -m scripts.preprocessing.preprocess_dataset3
```

Existing output directories and reports must be
backed up before reproducing the pipeline.

Reproduction requires access to the original
dataset and the exact annotation export versions.

## 12. Generated Reports

| Report | Description |
|---|---|
| dataset3_annotation_preparation_summary.json | Annotation candidate preparation |
| dataset3_annotation_tasks_summary.json | Annotation task distribution |
| dataset3_annotation_integration_summary.json | Initial annotation integration |
| dataset3_annotation_validation_summary.json | Initial technical validation |
| dataset3_annotation_revision_v4_summary.json | Annotation revision results |
| dataset3_annotation_final_validation_summary.json | Final annotation validation |
| dataset3_validation_split_summary.json | Stratified split statistics |
| dataset3_summary.json | Standardized preprocessing statistics |

Preprocessing reports are available under:

```text
results/preprocessing/
```

## 13. Limitations

- Dataset 3 is substantially smaller than the other
  benchmark datasets.
- Original image-level classes may not perfectly
  represent every object within an image.
- Manual bounding-box annotation introduces potential
  annotation subjectivity.
- Visual quality review does not guarantee that every
  annotation is semantically correct.
- Roboflow-exported images may contain JPEG
  re-encoding and orientation differences.
- Near-duplicate and correlated-image leakage
  assessment remains pending.
- Dataset splits are provisional until final
  leakage mitigation is completed.

## 14. Conclusion

Dataset 3 has been converted from an image
classification dataset into a standardized
two-class object detection dataset.

The resulting dataset contains 352 images and
363 bounding-box annotations.

The original testing partition has been preserved,
and the processed dataset uses the same YOLO
directory structure and semantic class IDs as
Dataset 1 and Dataset 2.

Dataset 3 annotation and preprocessing are complete.

Final benchmark eligibility remains conditional on
dataset validation, leakage mitigation, annotation
format conversion, and experimental split preparation.
