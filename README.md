
# Oil Palm Ripeness Cross-Domain Benchmark

A reproducible cross-domain object detection benchmark
for oil palm fresh fruit bunch (FFB) ripeness detection
using RF-DETR, YOLO11, and YOLOv8.

This project investigates the ability of object detection
models to generalize across palm oil mills and plantations
in Indonesia and Malaysia.

## Project Objectives

1. Harmonize class taxonomies across three public
   oil palm datasets.
2. Establish a consistent two-class object detection task.
3. Evaluate generalization between palm oil mills
   and plantations.
4. Evaluate cross-country generalization between
   Indonesia and Malaysia.
5. Compare RF-DETR, YOLO11, and YOLOv8 in terms
   of detection accuracy and inference speed.
6. Establish reproducible preprocessing, training,
   and evaluation protocols.

## Datasets

| Dataset | Location | Domain | Year | Original Annotation |
|---|---|---|---:|---|
| Dataset 1 | South Kalimantan, Indonesia | Palm oil mill | 2023 | YOLO detection |
| Dataset 2 | Central Kalimantan, Indonesia | Plantation | 2025 | YOLO detection |
| Dataset 3 | Malaysia | Outdoor plantation | 2024 | Image classification |

### Dataset Sources

- Dataset 1: [Scientific Data (2023)](https://www.nature.com/articles/s41597-023-01958-x) — [Data Repository](https://doi.org/10.57760/sciencedb.j00001.00713)
- Dataset 2: [Scientific Data (2025)](https://doi.org/10.1038/s41597-025-05227-x) — [Data Repository](https://doi.org/10.57760/SCIENCEDB.12647)
- Dataset 3: Data in Brief (2024) — [Zenodo Repository](https://zenodo.org/records/11114885)

### Original Dataset Statistics

| Dataset | Train | Validation | Test | Total Images | Annotated Objects |
|---|---:|---:|---:|---:|---:|
| Dataset 1 | 2908 | 835 | 417 | 4160 | 14558 |
| Dataset 2 | 10221 | 1583 | 765 | 12569 | 21825 |
| Dataset 3 | 371 | N/A | 95 | 466 | N/A |
| Total | 13500 | 2418 | 1277 | 17195 | 36383 |

The original annotated object count includes only
Dataset 1 and Dataset 2.

Dataset 3 originally provides image-level class labels.
Manual bounding-box annotation and subsequent validation
have now been completed.

## Unified Class Taxonomy

The benchmark adopts a strict class intersection strategy.

Only two shared ripeness classes are retained.

| Class ID | Class Name |
|---:|---|
| 0 | Unripe |
| 1 | Ripe |

Underripe is not merged into Unripe.

Overripe is not merged into Ripe.

Other classes are excluded from the primary benchmark.

### Original-to-Target Class Mapping

| Dataset | Unripe Original ID | Ripe Original ID |
|---|---|---|
| Dataset 1 | 4 | 3 |
| Dataset 2 | 4 | 2 |
| Dataset 3 | Directory-based label | Directory-based label |

Dataset 3 bounding-box annotations were manually prepared
using Roboflow and remapped into the benchmark taxonomy.

The complete class mapping policy is documented in:

- [Class Mapping Configuration](configs/class_mapping.yaml)
- [Class Harmonization](docs/class_harmonization.md)

## Preprocessing Results

All three datasets have been harmonized into the
shared two-class YOLO detection format.

### Image Distribution

| Dataset | Original Images | Train | Valid | Test | Retained Images |
|---|---:|---:|---:|---:|---:|
| Dataset 1 | 4160 | 2046 | 578 | 265 | 2889 |
| Dataset 2 | 12569 | 6080 | 1337 | 647 | 8064 |
| Dataset 3 | 466 | 222 | 56 | 74 | 352 |
| Total | 17195 | 8348 | 1971 | 986 | 11305 |

### Object Distribution

| Dataset | Unripe | Ripe | Total Objects |
|---|---:|---:|---:|
| Dataset 1 | 2913 | 2973 | 5886 |
| Dataset 2 | 9062 | 3307 | 12369 |
| Dataset 3 | 163 | 200 | 363 |
| Total | 12138 | 6480 | 18618 |

### Object Distribution by Split

| Split | Unripe | Ripe | Total Objects |
|---|---:|---:|---:|
| Train | 8547 | 4939 | 13486 |
| Valid | 2457 | 1060 | 3517 |
| Test | 1134 | 481 | 1615 |
| Total | 12138 | 6480 | 18618 |

These statistics describe the provisional preprocessed
datasets before final leakage mitigation.

The datasets retain their individual domain identities
and are not physically merged.

## Dataset 3 Annotation

Dataset 3 was converted from image classification
into object detection through manual bounding-box
annotation.

The annotation pipeline includes:

1. Raw dataset auditing.
2. Exact duplicate detection.
3. Target-class image selection.
4. Annotation task preparation.
5. Manual bounding-box annotation.
6. Roboflow annotation export.
7. Image orientation and identity verification.
8. Class ID remapping.
9. Numerical bounding-box corrections.
10. Additional pixel-level duplicate exclusions.
11. Technical and visual annotation validation.
12. Stratified validation split preparation.

The final annotation sources are:

| Partition | Roboflow Version |
|---|---:|
| Original training partition | 1 |
| Original testing partition | 4 |

Two additional pixel-level duplicates were excluded
during integration.

One testing annotation was corrected through
manual review and re-exported in Roboflow Version 4.

The final Dataset 3 contains 352 images
and 363 bounding-box annotations.

The original testing partition is preserved among
the retained eligible samples.

See the [Dataset 3 Preprocessing Report](docs/dataset3_preprocessing_report.md).

## Final Benchmark Dataset

M5's conservative risk-component policy retains **10,418 images** and **16,836 bounding boxes**. All eligible test images are preserved. Use `data/processed/benchmark_final/` for M6 and subsequent experiments.

| Dataset | Train | Valid | Test | Total |
|---|---:|---:|---:|---:|
| dataset1 | 1276 | 480 | 265 | 2021 |
| dataset2 | 6075 | 1337 | 647 | 8059 |
| dataset3 | 210 | 54 | 74 | 338 |

See [Final Dataset Validation Report](docs/dataset_validation_report.md) for methodology, exclusions, and limitations. Zero known retained leakage edges does not guarantee absence of undetected leakage.

## Model-Specific Dataset Formats

Use `data/processed/benchmark_final/` for YOLOv8 and YOLO11, and `data/processed/benchmark_coco/` for RF-DETR. Both formats contain identical image samples and equivalent bounding boxes. See [Format Conversion](docs/format_conversion.md) for setup, class IDs, and verification.

## Models

The following object detection models are planned
for the benchmark.

| Model | Architecture Family |
|---|---|
| RF-DETR | Transformer-based object detection |
| YOLO11 | YOLO-based object detection |
| YOLOv8 | YOLO-based object detection |

All models will use equivalent dataset samples
and the same semantic class definitions.

Model-specific annotation formats will be generated
from the shared harmonized datasets.

## Experimental Design

### In-Domain Evaluation

Models are trained and evaluated using different
splits from the same dataset.

This establishes a reference detection performance
for each domain.

### Cross-Domain Evaluation

Models are trained using source-domain data
and evaluated on an unseen target domain.

This measures generalization under geographical
and environmental domain shifts.

### Leave-One-Dataset-Out Evaluation

| Experiment | Training Domains | Testing Domain |
|---|---|---|
| LODO 1 | Dataset 2 + Dataset 3 | Dataset 1 |
| LODO 2 | Dataset 1 + Dataset 3 | Dataset 2 |
| LODO 3 | Dataset 1 + Dataset 2 | Dataset 3 |

Training and validation must use source-domain data only.

The held-out target domain must not be used for
model training, validation, or hyperparameter selection.

The final experimental protocol will be established
after dataset validation and leakage mitigation.

## Fixed Experimental Protocol

Six source-only training configurations and twelve test evaluation cases per architecture are defined in [Experimental Protocol](docs/experimental_protocol.md). The image-level splits are preserved; capture-level independence is not established. Use the explicit evaluation matrix for held-out testing.

## Evaluation Metrics

| Metric | Description |
|---|---|
| mAP@50 | Mean Average Precision at IoU 0.50 |
| mAP@50:95 | Mean Average Precision across IoU thresholds from 0.50 to 0.95 |
| Per-Class AP | Average Precision for each target class |
| Domain Drop | Detection performance degradation across domains |
| FPS | Number of images processed per second |
| Latency | Inference time per image |

Inference efficiency will be measured using
consistent hardware and benchmarking conditions.

## Repository Structure

```text
oil-palm-ripeness-cross-domain-benchmark/
├── configs/
│   ├── dataset1.yaml
│   └── class_mapping.yaml
├── data/                       # Local only
│   ├── raw/
│   │   ├── dataset1/
│   │   ├── dataset2/
│   │   └── dataset3/
│   ├── annotation/
│   │   └── dataset3/
│   └── processed/
│       ├── dataset1/
│       ├── dataset2/
│       └── dataset3/
├── docs/
│   ├── dataset_setup.md
│   ├── dataset2_audit.md
│   ├── dataset3_audit.md
│   ├── class_harmonization.md
│   ├── preprocessing_report.md
│   ├── dataset3_preprocessing_report.md
│   └── combined_dataset_statistics.md
├── results/
│   ├── audits/
│   ├── preprocessing/
│   └── visualizations/
├── scripts/
│   ├── audit_dataset1.py
│   ├── audit_dataset2.py
│   ├── audit_dataset3.py
│   ├── validate_dataset2.py
│   ├── visualize_dataset1.py
│   ├── visualize_dataset3.py
│   └── preprocessing/
│       ├── __init__.py
│       ├── common.py
│       ├── preprocess_dataset1.py
│       ├── preprocess_dataset2.py
│       ├── prepare_dataset3_annotation.py
│       ├── prepare_dataset3_annotation_tasks.py
│       ├── check_dataset3_class.py
│       ├── import_dataset3_annotations.py
│       ├── validate_dataset3_annotations.py
│       ├── revise_dataset3_annotations.py
│       ├── finalize_dataset3_validation.py
│       ├── prepare_dataset3_validation_split.py
│       └── preprocess_dataset3.py
├── .gitignore
└── README.md
```

Raw datasets, annotation workspaces, processed datasets,
model weights, and generated training outputs
are excluded from version control.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/bryansiagian/oil-palm-ripeness-cross-domain-benchmark.git
cd oil-palm-ripeness-cross-domain-benchmark
```

### 2. Install Dependencies

```bash
python -m pip install pillow pandas pyyaml ImageHash
```

Model-specific dependencies will be documented
during model integration.

### 3. Download the Datasets

Follow the [Dataset Setup Guide](docs/dataset_setup.md)
to download and extract the original datasets.

Dataset files are not distributed through this repository.

### 4. Run Dataset Audits

```bash
python scripts/audit_dataset1.py
python scripts/audit_dataset2.py
python scripts/audit_dataset3.py
```

### 5. Generate Initial Visualizations

```bash
python scripts/visualize_dataset1.py
python scripts/validate_dataset2.py
python scripts/visualize_dataset3.py
```

### 6. Preprocess Dataset 1 and Dataset 2

```bash
python -m scripts.preprocessing.preprocess_dataset1
python -m scripts.preprocessing.preprocess_dataset2
```

### 7. Prepare Dataset 3

Dataset 3 requires the original classification dataset
and the corresponding Roboflow annotation exports.

The complete preparation procedure is documented in:

[Dataset 3 Preprocessing Report](docs/dataset3_preprocessing_report.md)

After completing annotation integration, validation,
and split preparation, execute:

```bash
python -m scripts.preprocessing.preprocess_dataset3
```

### 8. Verify Processed Datasets

Each processed dataset follows this directory structure:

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

Dataset paths must be resolved relative to the
appropriate dataset root during model integration.

Existing output directories and summary reports must
be backed up before rerunning preprocessing scripts.

## Documentation

| Document | Description |
|---|---|
| [Dataset Setup](docs/dataset_setup.md) | Dataset acquisition and local setup |
| [Dataset 2 Audit](docs/dataset2_audit.md) | Dataset 2 integrity and audit results |
| [Dataset 3 Audit](docs/dataset3_audit.md) | Original Dataset 3 audit results |
| [Class Harmonization](docs/class_harmonization.md) | Unified taxonomy and mapping policies |
| [Preprocessing Report](docs/preprocessing_report.md) | Cross-dataset preprocessing methodology |
| [Dataset 3 Preprocessing](docs/dataset3_preprocessing_report.md) | Annotation, correction, and preprocessing |
| [Combined Dataset Statistics](docs/combined_dataset_statistics.md) | Harmonized dataset distributions |

## Preprocessing Reports

- [Dataset 1 Summary](results/preprocessing/dataset1_summary.json)
- [Dataset 2 Summary](results/preprocessing/dataset2_summary.json)
- [Dataset 3 Summary](results/preprocessing/dataset3_summary.json)
- [Dataset 3 Final Annotation Validation](results/preprocessing/dataset3_annotation_final_validation_summary.json)
- [Dataset 3 Validation Split](results/preprocessing/dataset3_validation_split_summary.json)

## Project Status

| Milestone | Description | Status |
|---|---|---|
| M0 | Initial Dataset Audit | Completed |
| M1 | Class Taxonomy Decision | Completed |
| M2 | Class Mapping and Documentation | Completed |
| M3 | Dataset 1 and Dataset 2 Preprocessing | Completed |
| M4 | Dataset 3 Annotation and Preprocessing | Completed |
| M5 | Dataset Validation and Leakage Detection | Completed |
| M6 | YOLO and COCO Format Conversion | Completed |
| M7 | Experimental Split and LODO Setup | Completed |
| M8 | Evaluation Pipeline | Pending |
| M9 | Model Integration | Pending |
| M10 | Final Benchmark and Analysis | Pending |

### Current Dataset Status

- [x] Original dataset auditing.
- [x] Unified class taxonomy.
- [x] Dataset 1 preprocessing.
- [x] Dataset 2 preprocessing.
- [x] Dataset 3 manual bounding-box annotation.
- [x] Dataset 3 annotation correction and validation.
- [x] Dataset 3 validation split preparation.
- [x] Dataset 3 preprocessing.
- [x] Final validation of all processed datasets.
- [x] Near-duplicate review and leakage mitigation.
- [x] Final experimental dataset preparation.
- [x] Model-specific annotation conversion.
- [ ] Final benchmark experiments.

## Known Limitations

- Dataset 1 has an unresolved one-object difference
  between the local audit and the original publication.
- Dataset 1 class mapping requires confirmation
  against authoritative dataset metadata.
- Dataset 2 has an unresolved difference of 1934 images
  between the local archive and reported dataset counts.
- Dataset 3 bounding-box annotations were manually created
  and may contain annotation subjectivity.
- Dataset 3 is substantially smaller than Dataset 1
  and Dataset 2.
- Dataset 3 export images may differ in orientation
  and JPEG encoding from the original images.
- Known candidate leakage has been mitigated under the documented
  screening policy; undetected correlated frames and rotations remain possible.
- Shared class names do not guarantee identical
  ripeness grading criteria across all domains.
- Removing non-target-only images limits evaluation
  of false positives on those scenes.

## Reproducibility

The benchmark maintains:

- Version-controlled dataset configurations.
- Documented class mapping policies.
- Reproducible preprocessing scripts.
- Versioned annotation integration procedures.
- Recorded integrity checks and dataset statistics.
- Consistent experimental dataset assignments.
- Shared training and evaluation protocols.

Exact reproduction of Dataset 3 requires access
to the corresponding annotation export versions.

Final benchmark training must wait until leakage
mitigation and experimental split preparation
have been completed.

## Acknowledgments

This project uses publicly available oil palm datasets
published through Scientific Data, Data in Brief,
Science Data Bank, and Zenodo.

All original datasets and derived annotations remain
subject to their applicable licenses and usage conditions.
