
# Combined Dataset Statistics

## 1. Overview

This document summarizes the harmonized datasets
after annotation and preprocessing, but before
final duplicate and leakage mitigation.

All datasets use the following target taxonomy:

| Class ID | Class Name |
|---|---|
| 0 | Unripe |
| 1 | Ripe |

## 2. Dataset Domains

| Dataset | Country | Domain | Year |
|---|---|---|---:|
| Dataset 1 | Indonesia | Palm oil mill | 2023 |
| Dataset 2 | Indonesia | Plantation | 2025 |
| Dataset 3 | Malaysia | Outdoor plantation | 2024 |

## 3. Image Retention

| Dataset | Raw Images | Retained Images | Excluded Images | Retention |
|---|---:|---:|---:|---:|
| Dataset 1 | 4160 | 2889 | 1271 | 69.45% |
| Dataset 2 | 12569 | 8064 | 4505 | 64.16% |
| Dataset 3 | 466 | 352 | 114 | 75.54% |
| Total | 17195 | 11305 | 5890 | 65.75% |

Dataset 3 retention includes duplicate exclusions
and non-target class filtering.

## 4. Image Distribution

| Dataset | Train | Valid | Test | Total |
|---|---:|---:|---:|---:|
| Dataset 1 | 2046 | 578 | 265 | 2889 |
| Dataset 2 | 6080 | 1337 | 647 | 8064 |
| Dataset 3 | 222 | 56 | 74 | 352 |
| Total | 8348 | 1971 | 986 | 11305 |

## 5. Object Distribution

| Dataset | Unripe | Ripe | Total |
|---|---:|---:|---:|
| Dataset 1 | 2913 | 2973 | 5886 |
| Dataset 2 | 9062 | 3307 | 12369 |
| Dataset 3 | 163 | 200 | 363 |
| Total | 12138 | 6480 | 18618 |

## 6. Object Distribution by Split

| Split | Unripe | Ripe | Total |
|---|---:|---:|---:|
| Train | 8547 | 4939 | 13486 |
| Valid | 2457 | 1060 | 3517 |
| Test | 1134 | 481 | 1615 |
| Total | 12138 | 6480 | 18618 |

## 7. Dataset Contribution

| Dataset | Images | Image Contribution |
|---|---:|---:|
| Dataset 1 | 2889 | 25.56% |
| Dataset 2 | 8064 | 71.33% |
| Dataset 3 | 352 | 3.11% |
| Total | 11305 | 100.00% |

Dataset 2 contributes the majority of images.

The imbalance between dataset sizes must be
considered when interpreting pooled evaluation
results and cross-domain performance.

## 8. Class Distribution

| Class | Objects | Contribution |
|---|---:|---:|
| Unripe | 12138 | 65.20% |
| Ripe | 6480 | 34.80% |
| Total | 18618 | 100.00% |

The harmonized dataset has an uneven object
distribution between the two target classes.

Per-class performance should therefore be reported
alongside aggregate detection metrics.

## 9. Dataset Locations

```text
data/processed/
├── dataset1/
├── dataset2/
└── dataset3/
```

Each dataset maintains separate domain identities
and individual train, validation, and test splits.

The statistics in this document do not imply
that the datasets have been physically merged.

## 10. Benchmark Status

| Task | Status |
|---|---|
| Dataset acquisition | Completed |
| Dataset auditing | Completed |
| Class harmonization | Completed |
| Dataset 1 preprocessing | Completed |
| Dataset 2 preprocessing | Completed |
| Dataset 3 annotation | Completed |
| Dataset 3 preprocessing | Completed |
| Final dataset validation | Pending |
| Near-duplicate leakage mitigation | Pending |
| Annotation format conversion | Pending |
| Experimental split preparation | Pending |
| Final benchmark training | Pending |

## 11. Source Reports

- [Dataset 1 Summary](../results/preprocessing/dataset1_summary.json)
- [Dataset 2 Summary](../results/preprocessing/dataset2_summary.json)
- [Dataset 3 Summary](../results/preprocessing/dataset3_summary.json)
- [Dataset 3 Preprocessing Report](dataset3_preprocessing_report.md)

## 12. Important Note

All statistics represent the provisional
preprocessed datasets.

Image counts, object counts, and split assignments
may change after final leakage mitigation.

These statistics must not be treated as the
final benchmark dataset specification.
