# Final Dataset Validation and Leakage Mitigation

## Status

M5 completed for the declared screening protocol. The dataset is ready for M6 format conversion, not yet for final benchmark training.

Benchmark root: `data/processed/benchmark_final/`.

## Method

The initial 11,305-image dataset passed image and annotation checks and SHA-256 exact-duplicate screening. A 64-bit pHash scan (Hamming threshold 8) found 4,441 candidates. All 861 priority pairs were manually reviewed: 778 confirmed and 83 rejected. The initial mitigation excluded 660 images while preserving test samples.

To avoid an additional manual-review cycle, same-split non-rejected candidates are conservatively added as risk edges. Each connected component keeps samples only from its highest-priority split (test > validation > train). Risk edges are not confirmed duplicates. The rule is applied transitively, including newly exposed bridges.

Additional risk exclusions: **227**. Total exclusions: **887**. Retained images: **10418** (92.15%).

## Final distribution

| Dataset | Split | Images | Unripe | Ripe | Objects | Additional risk exclusions |
|---|---|---:|---:|---:|---:|---:|
| dataset1 | train | 1276 | 1232 | 1363 | 2595 | 199 |
| dataset1 | valid | 480 | 520 | 497 | 1017 | 27 |
| dataset1 | test | 265 | 266 | 246 | 512 | 0 |
| dataset2 | train | 6075 | 6439 | 2664 | 9103 | 0 |
| dataset2 | valid | 1337 | 1789 | 443 | 2232 | 0 |
| dataset2 | test | 647 | 834 | 195 | 1029 | 0 |
| dataset3 | train | 210 | 97 | 121 | 218 | 0 |
| dataset3 | valid | 54 | 25 | 31 | 56 | 1 |
| dataset3 | test | 74 | 34 | 40 | 74 | 0 |
| **Total** | | **10418** | **11236** | **5600** | **16836** | **227** |

![Aggregate dataset retention](../results/validation/benchmark_final_distribution.svg)

## Verification

- Remaining confirmed cross-split edges: 0.
- Remaining same-split risk edges bridging excluded and retained images: 0.
- Test images excluded: 0. Original split assignments are unchanged for retained samples.
- All copied image/label bytes checked against the pre-mitigation SHA-256 snapshot; paired file sets, label coordinates, class coverage and YOLO YAML checked.
- Source and first-pass benchmark directories remain unchanged.

## Reproduction and artifacts

From the repository root, with the completed first-pass benchmark and source artifacts present:

```bash
python -m scripts.validation.finalize_benchmark_dataset --apply
```

- [First-pass report](../results/validation/leakage_mitigation_summary.json)
- [Final summary](../results/validation/benchmark_final_summary.json)
- [Final exclusion manifest](../results/validation/benchmark_final_exclusions.csv)
- Local annotation previews: `data/processed/benchmark_final_previews/` (not tracked).

## Limitations

- Same-split candidate edges are conservatively grouped, not manually confirmed duplicates.
- This policy can exclude genuinely distinct images connected by false-positive risk edges.
- Rejected pairs are not direct graph edges; indirect risk connections do not establish identity.
- pHash is not rotation invariant and may miss crops or correlated video frames.
- Zero residual known edges does not prove absence of all leakage; capture provenance should be considered in M7.
- Test samples are retained from the eligible preprocessed splits; no test image is excluded by this policy.
- Dataset 1 class mapping and source-count discrepancies remain documented limitations.

M6 must use the final benchmark root, not the provisional processed datasets or first-pass benchmark. M7 defines the final experimental protocol, including capture-group provenance where available and held-out domain isolation.
