# M7 — Experimental Split and LODO Protocol

Use the M5 image-level splits and M6 equivalent annotations. No new random split is performed. A single checkpoint per model, source configuration and seed is reused for all assigned test domains.

| Training ID | Source domains | Train images | Validation images | Test domains |
|---|---|---:|---:|---|
| `single_d1` | dataset1 | 1276 | 480 | dataset1, dataset2, dataset3 |
| `lodo_d1` | dataset2, dataset3 | 6285 | 1391 | dataset1 |
| `single_d2` | dataset2 | 6075 | 1337 | dataset1, dataset2, dataset3 |
| `lodo_d2` | dataset1, dataset3 | 1486 | 534 | dataset2 |
| `single_d3` | dataset3 | 210 | 54 | dataset1, dataset2, dataset3 |
| `lodo_d3` | dataset1, dataset2 | 7351 | 1817 | dataset3 |

Six fits and twelve test evaluations per architecture per seed: 3 in-domain, 6 directed cross-domain and 3 LODO. With RF-DETR, YOLO11 and YOLOv8, the minimum is 18 fits and 36 test evaluations for a single seed/variant.

## Isolation rules

- Fit and checkpoint selection use source train and source validation only. LODO excludes the target domain completely from fitting and tuning. No source test is used for fitting, either.
- Evaluate the fixed checkpoint only against the listed target test split. Do not tune on these results. Reset to the same declared pretrained initialization for each independent fit; never reuse a fine-tuned checkpoint from another source configuration.
- Local fit views contain only train and valid. For RF-DETR, disable automatic test evaluation (`run_test=False` in supported versions); M9 must verify the pinned API. For YOLO, never interpret validation fallback as test performance. M8 uses the explicit evaluation matrix and canonical test annotations.
- Models share image identities, classes and split membership. Use the same declared seed(s), evaluation policy, hardware and comparable training budget. Record architecture variants, preprocessing, hyperparameters, software versions, and checkpoint selection in M9. Single-seed results are descriptive, not uncertainty estimates.
- Report LODO per held-out domain. For directed cross-domain domain drop, subtract target mAP from the same checkpoint’s source-domain test mAP (percentage points if mAP is scaled to 0–100). Do not compare against a separately selected target-trained checkpoint.

## Capture provenance limitation

Dataset 1 has 63 filename-prefix groups, of which 63 span multiple splits. The prefix is an unverified proxy, not a confirmed video ID. Datasets 1 and 2 contain extracted video frames; verified video/tree/physical bunch IDs are not available in the M6 manifest. Dataset 3 uses generated filenames. M5 removes known leakage, but this does not prove capture-level independence.

Preserve the predeclared eligible test sets. In-domain scores and domain-drop estimates may be optimistic/confounded by correlated frames; do not describe them as capture-disjoint results. A provenance-based group-held-out sensitivity analysis is recommended if metadata is obtained; it is not part of this primary image-split protocol.

Sources: [Dataset 1 paper](https://doi.org/10.1038/s41597-023-01958-x), [Dataset 2 paper](https://doi.org/10.1038/s41597-025-05227-x).

## Reproduce

```bash
python -m scripts.preprocessing.prepare_benchmark_experiments
```

Local fit views: `data/processed/benchmark_experiments/<training_id>/{yolo,coco}/`. YOLO YAML contains a machine-local absolute path and is generated on each machine. Hardlinks are used when supported; treat linked image and label files as read-only. Use `--copy` on a fresh run for independent copies. No generated image/label files are tracked.

- [Protocol JSON](../configs/experiments/benchmark_protocol.json)
- [Evaluation matrix](../results/experiments/evaluation_matrix.csv)
- [Setup summary](../results/experiments/experiment_setup_summary.json)
- [Capture audit](../results/experiments/capture_provenance_audit.json)

M7 authorizes M8 evaluation setup. Model-specific loader/prediction smoke tests and training configurations remain M9 tasks.
