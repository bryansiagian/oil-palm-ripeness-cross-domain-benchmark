# M6 — YOLO and COCO Format Conversion

The M5 benchmark remains the canonical YOLO dataset. M6 exports a separate COCO detection dataset without changing splits, classes, or source labels.

| Format | Local root | Models |
|---|---|---|
| YOLO | `data/processed/benchmark_final/` | YOLOv8 / YOLO11 |
| COCO | `data/processed/benchmark_coco/` | RF-DETR |

Each COCO domain contains `train`, `valid`, and `test` directories. Each split contains the original image files and `_annotations.coco.json`.

| Class | YOLO ID | COCO category ID |
|---|---:|---:|
| Unripe | 0 | 1 |
| Ripe | 1 | 2 |

Use the explicit class mapping when comparing predictions. COCO category IDs are not necessarily model output indices. Pin the model versions and verify loader/prediction mappings in M9.

YOLO normalized center-width-height is converted to COCO pixel top-left-width-height using the stored image dimensions. Area is bounding-box width times height. No segmentation masks are inferred. Tiny boundary overflow within 1e-6 normalized units is clipped; round-trip error must remain within that tolerance.

| Dataset | Split | Images | Unripe | Ripe | Objects |
|---|---|---:|---:|---:|---:|
| dataset1 | train | 1276 | 1232 | 1363 | 2595 |
| dataset1 | valid | 480 | 520 | 497 | 1017 |
| dataset1 | test | 265 | 266 | 246 | 512 |
| dataset2 | train | 6075 | 6439 | 2664 | 9103 |
| dataset2 | valid | 1337 | 1789 | 443 | 2232 |
| dataset2 | test | 647 | 834 | 195 | 1029 |
| dataset3 | train | 210 | 97 | 121 | 218 |
| dataset3 | valid | 54 | 25 | 31 | 56 |
| dataset3 | test | 74 | 34 | 40 | 74 |
| **Total** | | **10418** | **11236** | **5600** | **16836** |

## Reproduction

Run from the repository root after recreating the M5 final dataset:

```bash
python -m pip install pillow pyyaml
python -m scripts.preprocessing.convert_benchmark_formats
```

Generated images and COCO annotations remain local under `data/processed/`. The tracked manifest links each image to both formats. The conversion does not authorize final model training; M7 must establish source-only validation and held-out domain isolation, and account for capture provenance where available.

- [Conversion summary](../results/conversion/format_conversion_summary.json)
- [Image manifest](../results/conversion/image_manifest.csv)
- [M5 validation report](dataset_validation_report.md)
- [RF-DETR dataset formats](https://rfdetr.roboflow.com/latest/learn/train/dataset-formats/)
