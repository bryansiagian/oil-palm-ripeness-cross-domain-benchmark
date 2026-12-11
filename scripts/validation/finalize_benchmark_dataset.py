"""Close M5: conservative residual leakage mitigation, verification and reporting.

The original processed datasets and first-pass benchmark remain untouched.
Pending same-split candidates are risk edges, not confirmed duplicates.
Run from the repository root: python -m scripts.validation.finalize_benchmark_dataset --apply
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

from PIL import Image, ImageDraw

from scripts.validation import mitigate_leakage as m
from scripts.validation.validate_structure import validate_dataset, validate_yaml
from scripts.preprocessing.common import parse_annotation

ROOT, SOURCE, REPORT = m.ROOT, m.SOURCE, m.REPORT
DEST = SOURCE / 'benchmark_final'
PREVIEWS = SOURCE / 'benchmark_final_previews'
SUMMARY = REPORT / 'benchmark_final_summary.json'
MANIFEST = REPORT / 'benchmark_final_exclusions.csv'
CHART = REPORT / 'benchmark_final_distribution.svg'
DOC = ROOT / 'docs/dataset_validation_report.md'
README = ROOT / 'README.md'
FIELDS = m.FIELDS + ['exclusion_type']


def plan(index, final, previous):
    """Use confirmed cross-split edges plus non-rejected same-split risk edges."""
    adj, confirmed = m.confirmed_graph(index, final)
    base_components, base_exclusions = m.plan_exclusions(index, adj)
    recorded = {r['image_path'] for r in m.read_csv(m.MANIFEST)}
    m.require(recorded == set(base_exclusions), 'First-pass exclusion manifest mismatch.')
    bridges, contradictions = m.find_bridge_candidates(index, base_exclusions, base_components)
    m.require(len(bridges) == previous['totals']['pending_same_split_bridge_pairs'],
              'First-pass bridge count mismatch.')
    decisions = {}
    for row in m.read_csv(m.DECISIONS):
        key = row['pair_key']
        m.require(key not in decisions, 'Duplicate review decision.')
        decisions[key] = row['review_status']
    graph = defaultdict(set, {p: set(neighbors) for p, neighbors in adj.items()})
    risk_edges, rejected_edges, seen = set(), set(), set()
    for row in m.read_csv(m.QUEUE):
        a, b = row['image_a'], row['image_b']
        m.require(a in index and b in index and a != b, 'Invalid candidate endpoint.')
        edge = tuple(sorted((a, b)))
        m.require(edge not in seen, 'Duplicate candidate pair.')
        seen.add(edge)
        status = decisions.get(m.pair_key(a, b), 'pending')
        m.require(status in ('pending', 'uncertain', 'confirmed', 'rejected'), 'Unknown decision.')
        same_split = (index[a]['dataset'], index[a]['split']) == (index[b]['dataset'], index[b]['split'])
        if status == 'rejected':
            rejected_edges.add(edge)
        if row['priority'] == 'P4_LOW':
            m.require(same_split, 'Unexpected P4 relationship.')
            if status != 'rejected':
                risk_edges.add(edge)
                graph[a].add(b)
                graph[b].add(a)
        else:
            m.require(not same_split and status in ('confirmed', 'rejected'),
                      'Unresolved priority candidate.')
            m.require((edge in confirmed) == (status == 'confirmed'), 'Confirmed decision mismatch.')
    m.require(len(seen) == final['totals']['all_candidates'], 'Queue count mismatch.')
    components, exclusions = m.plan_exclusions(index, graph)
    m.require(set(base_exclusions) <= set(exclusions), 'First-pass exclusion would be reversed.')
    for path, row in exclusions.items():
        original = path in base_exclusions
        row['component_id'] = row['component_id'].replace('CONF-', 'RISK-', 1)
        row['reason'] = ('confirmed_component_lower_priority_split' if original
                         else 'conservative_same_split_risk_component')
        row['exclusion_type'] = 'confirmed_first_pass' if original else 'additional_risk_exclusion'
    m.require(all(r['split'] != 'test' for r in exclusions.values()), 'Test sample excluded.')
    # Confirm every retained node in each risk component belongs to a single split.
    mixed_components = 0
    membership = {}
    for cid, members in components.items():
        for p in members:
            membership[p] = cid
        original_splits = {index[p]['split'] for p in members}
        retained_splits = {index[p]['split'] for p in members if p not in exclusions}
        m.require(len(retained_splits) == 1, 'Risk component not isolated.')
        mixed_components += len(original_splits) > 1
    remaining_confirmed = sum(a not in exclusions and b not in exclusions for a, b in confirmed)
    residual_bridges = sum((a in exclusions) != (b in exclusions) for a, b in risk_edges)
    m.require(remaining_confirmed == 0 and residual_bridges == 0, 'Known leakage constraint remains.')
    rejected_inside = sum(a in membership and membership[a] == membership.get(b) for a, b in rejected_edges)
    extra = {p for p in exclusions if p not in base_exclusions}
    return exclusions, extra, {
        'confirmed_pairs': len(confirmed), 'same_split_risk_edges': len(risk_edges),
        'first_pass_confirmed_components': len(base_components),
        'mixed_split_risk_components': mixed_components,
        'first_pass_excluded_images': len(base_exclusions),
        'first_pass_bridge_pairs': len(bridges),
        'additional_risk_excluded_images': len(extra),
        'remaining_confirmed_cross_split_pairs': remaining_confirmed,
        'remaining_same_split_bridges': residual_bridges,
        'rejected_pairs_inside_risk_components': rejected_inside,
        'rejected_pairs_inside_first_pass_components': contradictions,
        'test_images_excluded': 0,
    }


def build_report(index, exclusions, extra, graph, input_hashes, structures):
    datasets = m.distribution(index, exclusions)  # rejects empty splits or missing classes
    for d, splits in datasets.items():
        for s, stats in splits.items():
            stats['additional_risk_excluded_images'] = sum(index[p]['dataset'] == d and index[p]['split'] == s for p in extra)
    before = m.stats(list(index.values()))
    after = m.stats([r for p, r in index.items() if p not in exclusions])
    excluded = m.stats(list(exclusions.values()))
    for key in before:
        m.require(before[key] == after[key] + excluded[key], f'Accounting mismatch: {key}')
    return {
        'stage': 'M5_FINAL',
        'policy': 'conservative_risk_components_test_over_valid_over_train',
        'source': m.relative(SOURCE), 'first_pass_benchmark': m.relative(m.DEST),
        'destination': m.relative(DEST), 'input_artifact_sha256': input_hashes,
        'source_structure_status': {d: r['status'] for d, r in structures.items()},
        'totals': {**graph, 'before': before, 'excluded': excluded, 'after': after,
                   'retention_percent': round(100 * after['images'] / before['images'], 4)},
        'datasets': datasets, 'source_dataset_modified': False,
        'first_pass_benchmark_modified': False, 'review_decisions_modified': False,
        'limitations': [
            'Same-split candidate edges are conservatively grouped, not manually confirmed duplicates.',
            'This policy can exclude genuinely distinct images connected by false-positive risk edges.',
            'Rejected pairs are not direct graph edges; indirect risk connections do not establish identity.',
            'pHash is not rotation invariant and may miss crops or correlated video frames.',
            'Zero residual known edges does not prove absence of all leakage; capture provenance should be considered in M7.',
            'Test samples are retained from the eligible preprocessed splits; no test image is excluded by this policy.',
            'Dataset 1 class mapping and source-count discrepancies remain documented limitations.',
        ],
    }


def make_previews(stage, output, index, exclusions):
    """Deterministic visual samples; local only, no redistribution of dataset photos."""
    output.mkdir()
    samples = []
    colors = {0: '#3678d4', 1: '#15803d'}
    names = {0: 'Unripe', 1: 'Ripe'}
    for d in m.DATASETS:
        canvas = Image.new('RGB', (1200, 710), '#f4f5f7')
        draw = ImageDraw.Draw(canvas)
        draw.text((15, 12), f'{d.upper()} - deterministic annotation previews', fill='#172033')
        for col, split in enumerate(m.SPLITS):
            rows = sorted((r for p, r in index.items() if p not in exclusions and r['dataset'] == d and r['split'] == split), key=lambda r: r['image_sha256'])
            used = set()
            for cls in (0, 1):
                field = 'unripe_objects' if cls == 0 else 'ripe_objects'
                options = [r for r in rows if r[field] > 0]
                row = next((r for r in options if r['image_path'] not in used), options[0])
                used.add(row['image_path'])
                image_path = stage / (ROOT / row['image_path']).relative_to(SOURCE)
                label_path = stage / (ROOT / row['label_path']).relative_to(SOURCE)
                with Image.open(image_path) as source:
                    # M5.4 verified all source EXIF orientations are 1.
                    m.require(source.getexif().get(274, 1) == 1, 'Unexpected image orientation.')
                    image = source.convert('RGB')
                image.thumbnail((380, 292), Image.Resampling.LANCZOS)
                overlay = ImageDraw.Draw(image)
                w, h = image.size
                for line_no, line in enumerate(label_path.read_text(encoding='utf-8').splitlines(), 1):
                    if not line.strip():
                        continue
                    cid, coords = parse_annotation(line, label_path, line_no)
                    x, y, bw, bh = map(float, coords)
                    box = (min(w-1, max(0, round((x-bw/2)*w))), min(h-1, max(0, round((y-bh/2)*h))),
                           min(w-1, max(0, round((x+bw/2)*w))), min(h-1, max(0, round((y+bh/2)*h))))
                    overlay.rectangle(box, outline=colors[cid], width=2)
                x0, y0 = 10 + col*400, 40 + cls*330
                canvas.paste(image, (x0+(380-w)//2, y0+20+(292-h)//2))
                draw.text((x0, y0), f'{split.upper()} / {names[cls]}', fill='#172033')
                samples.append({'dataset': d, 'split': split, 'target_class': names[cls], 'image_path': row['image_path']})
        canvas.save(output / f'{d}_annotations.jpg', quality=90)
    return samples


def make_chart(summary):
    """Small tracked SVG with aggregate counts only."""
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="880" height="360" viewBox="0 0 880 360">',
             '<rect width="880" height="360" fill="white"/>',
             '<g font-family="Arial,sans-serif" fill="#172033">',
             '<text x="24" y="32" font-size="20" font-weight="bold">Dataset retention by domain</text>',
             '<text x="24" y="55" font-size="12">Original processed images vs conservative benchmark images</text>',
             '<rect x="24" y="72" width="14" height="12" fill="#a6b2c2"/><text x="44" y="83" font-size="12">Before</text>',
             '<rect x="130" y="72" width="14" height="12" fill="#246b91"/><text x="150" y="83" font-size="12">After</text>']
    max_count = max(sum(r['before']['images'] for r in s.values()) for s in summary['datasets'].values())
    for i, (d, splits) in enumerate(summary['datasets'].items()):
        y = 104 + i*78
        before = sum(r['before']['images'] for r in splits.values())
        after = sum(r['after']['images'] for r in splits.values())
        parts.append(f'<text x="24" y="{y+18}" font-size="14">{d}</text>')
        for dy, n, color in ((0, before, '#a6b2c2'), (25, after, '#246b91')):
            width = 620*n/max_count
            parts.append(f'<rect x="128" y="{y+dy}" width="{width:.1f}" height="18" fill="{color}" rx="2"/>')
            parts.append(f'<text x="{138+width:.1f}" y="{y+dy+14}" font-size="12">{n:,}</text>')
    return '\n'.join(parts + ['</g></svg>']) + '\n'


def make_document(summary):
    t = summary['totals']
    lines = ['# Final Dataset Validation and Leakage Mitigation', '',
             '## Status', '',
             'M5 completed for the declared screening protocol. The dataset is ready for M6 format conversion, not yet for final benchmark training.', '',
             f'Benchmark root: `{m.relative(DEST)}/`.', '',
             '## Method', '',
             'The initial 11,305-image dataset passed image and annotation checks and SHA-256 exact-duplicate screening. A 64-bit pHash scan (Hamming threshold 8) found 4,441 candidates. All 861 priority pairs were manually reviewed: 778 confirmed and 83 rejected. The initial mitigation excluded 660 images while preserving test samples.', '',
             'To avoid an additional manual-review cycle, same-split non-rejected candidates are conservatively added as risk edges. Each connected component keeps samples only from its highest-priority split (test > validation > train). Risk edges are not confirmed duplicates. The rule is applied transitively, including newly exposed bridges.', '',
             f"Additional risk exclusions: **{t['additional_risk_excluded_images']}**. Total exclusions: **{t['excluded']['images']}**. Retained images: **{t['after']['images']}** ({t['retention_percent']:.2f}%).", '',
             '## Final distribution', '',
             '| Dataset | Split | Images | Unripe | Ripe | Objects | Additional risk exclusions |',
             '|---|---|---:|---:|---:|---:|---:|']
    for d, splits in summary['datasets'].items():
        for s, row in splits.items():
            a = row['after']
            lines.append(f"| {d} | {s} | {a['images']} | {a['unripe']} | {a['ripe']} | {a['objects']} | {row['additional_risk_excluded_images']} |")
    a = t['after']
    lines.extend([f"| **Total** | | **{a['images']}** | **{a['unripe']}** | **{a['ripe']}** | **{a['objects']}** | **{t['additional_risk_excluded_images']}** |", '',
                  '![Aggregate dataset retention](../results/validation/benchmark_final_distribution.svg)', '',
                  '## Verification', '',
                  f"- Remaining confirmed cross-split edges: {t['remaining_confirmed_cross_split_pairs']}.",
                  f"- Remaining same-split risk edges bridging excluded and retained images: {t['remaining_same_split_bridges']}.",
                  '- Test images excluded: 0. Original split assignments are unchanged for retained samples.',
                  '- All copied image/label bytes checked against the pre-mitigation SHA-256 snapshot; paired file sets, label coordinates, class coverage and YOLO YAML checked.',
                  '- Source and first-pass benchmark directories remain unchanged.', '',
                  '## Reproduction and artifacts', '',
                  'From the repository root, with the completed first-pass benchmark and source artifacts present:', '',
                  '```bash', 'python -m scripts.validation.finalize_benchmark_dataset --apply', '```', '',
                  '- [First-pass report](../results/validation/leakage_mitigation_summary.json)',
                  '- [Final summary](../results/validation/benchmark_final_summary.json)',
                  '- [Final exclusion manifest](../results/validation/benchmark_final_exclusions.csv)',
                  f'- Local annotation previews: `{m.relative(PREVIEWS)}/` (not tracked).', '',
                  '## Limitations', ''])
    lines.extend('- ' + item for item in summary['limitations'])
    lines.extend(['', 'M6 must use the final benchmark root, not the provisional processed datasets or first-pass benchmark. M7 defines the final experimental protocol, including capture-group provenance where available and held-out domain isolation.', ''])
    return '\n'.join(lines)


def update_readme(summary):
    text = README.read_text(encoding='utf-8')
    m.require('## Models' in text and '## Final Benchmark Dataset' not in text, 'Unexpected README structure; no files published.')
    t = summary['totals']
    rows = ['## Final Benchmark Dataset', '',
            f"M5's conservative risk-component policy retains **{t['after']['images']:,} images** and **{t['after']['objects']:,} bounding boxes**. All eligible test images are preserved. Use `{m.relative(DEST)}/` for M6 and subsequent experiments.", '',
            '| Dataset | Train | Valid | Test | Total |', '|---|---:|---:|---:|---:|']
    for d, splits in summary['datasets'].items():
        counts = [splits[s]['after']['images'] for s in m.SPLITS]
        rows.append(f'| {d} | {counts[0]} | {counts[1]} | {counts[2]} | {sum(counts)} |')
    rows.extend(['', 'See [Final Dataset Validation Report](docs/dataset_validation_report.md) for methodology, exclusions, and limitations. Zero known retained leakage edges does not guarantee absence of undetected leakage.', '', ''])
    text = text.replace('## Models', '\n'.join(rows) + '## Models', 1)
    text = text.replace('| M5 | Dataset Validation and Leakage Detection | In Progress |', '| M5 | Dataset Validation and Leakage Detection | Completed |')
    text = text.replace('- [ ] Final validation of all processed datasets.', '- [x] Final validation of all processed datasets.')
    text = text.replace('- [ ] Near-duplicate review and leakage mitigation.', '- [x] Near-duplicate review and leakage mitigation.')
    text = text.replace('- Near-duplicate and correlated-image leakage assessment\n  is not yet complete.', '- Known candidate leakage has been mitigated under the documented\n  screening policy; undetected correlated frames and rotations remain possible.')
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Publish the conservative benchmark, report, and README update.')
    args = parser.parse_args()
    final, previous = m.read_json(m.FINAL), m.read_json(m.SUMMARY)
    m.require(previous['status'] == 'APPLIED_AND_VERIFIED' and m.DEST.is_dir(), 'First-pass benchmark is not complete.')
    hashes = m.verify_artifacts(final)
    hashes[m.relative(m.FINAL)] = m.sha(m.FINAL)
    m.require(previous['input_artifact_sha256'] == hashes, 'First-pass inputs no longer match.')
    m.require(m.sha(m.MANIFEST) == previous['exclusion_manifest_sha256'], 'First-pass manifest changed.')
    m.require(m.sha(m.BRIDGES) == previous['bridge_candidates_sha256'], 'First-pass bridge report changed.')
    for p in (m.SUMMARY, m.MANIFEST, m.BRIDGES):
        hashes[m.relative(p)] = m.sha(p)
    index = m.load_snapshot(final)
    structures = {d: validate_dataset(d) for d in m.DATASETS}
    m.require(all(r['status'] == 'PASSED' for r in structures.values()), 'Source structure failed.')
    m.verify_source(index)
    exclusions, extra, graph = plan(index, final, previous)
    summary = build_report(index, exclusions, extra, graph, hashes, structures)
    for d, splits in summary['datasets'].items():
        for s, r in splits.items():
            print(f"{d}/{s}: {r['before']['images']} -> {r['after']['images']} (additional: {r['additional_risk_excluded_images']})")
    print(json.dumps(summary['totals'], indent=2))
    if not args.apply:
        print('DRY_RUN_COMPLETED - no files changed.')
        return 0
    outputs = (DEST, PREVIEWS, SUMMARY, MANIFEST, CHART, DOC)
    m.require(not any(p.exists() for p in outputs), 'Final output already exists; refusing overwrite.')
    # Check README compatibility before staging any copies.
    readme_bytes = README.read_bytes()
    readme_text = update_readme(summary)
    DOC.parent.mkdir(parents=True, exist_ok=True)
    published = []
    with TemporaryDirectory(prefix='final_benchmark_', dir=SOURCE) as source_tmp, TemporaryDirectory(prefix='final_reports_', dir=ROOT) as report_tmp:
        stage = Path(source_tmp) / 'benchmark_final'
        stage.mkdir()
        preview_stage = Path(source_tmp) / 'previews'
        tmp = Path(report_tmp)
        m.build_clean_dataset(stage, index, exclusions)
        for d in m.DATASETS:
            errors = []
            m.require(validate_yaml(stage / d, errors), f'Invalid final YAML: {errors}')
        samples = make_previews(stage, preview_stage, index, exclusions)
        summary.update({'status': 'FINALIZED_AND_VERIFIED', 'output_byte_integrity_verified': True,
                        'approved_for_format_conversion': True, 'approved_for_final_benchmark_training': False,
                        'local_visual_preview_samples': samples})
        m.write_csv(tmp / MANIFEST.name, FIELDS, [exclusions[p] for p in sorted(exclusions)])
        (tmp / CHART.name).write_text(make_chart(summary), encoding='utf-8')
        (tmp / DOC.name).write_text(make_document(summary), encoding='utf-8')
        (tmp / README.name).write_text(readme_text, encoding='utf-8')
        summary['output_artifact_sha256'] = {m.relative(p): m.sha(tmp / p.name) for p in (MANIFEST, CHART, DOC, README)}
        m.write_json(tmp / SUMMARY.name, summary)
        for name, digest in hashes.items():
            m.require(m.sha(ROOT / name) == digest, f'Input changed during execution: {name}')
        m.require(README.read_bytes() == readme_bytes, 'README changed during execution.')
        m.require(not any(p.exists() for p in outputs), 'Final output appeared during execution.')
        try:
            for src, dst in [(stage, DEST), (preview_stage, PREVIEWS), (tmp / MANIFEST.name, MANIFEST),
                             (tmp / CHART.name, CHART), (tmp / DOC.name, DOC), (tmp / SUMMARY.name, SUMMARY)]:
                src.rename(dst)
                published.append(dst)
            (tmp / README.name).replace(README)
        except Exception:
            # Roll back only files created in this run; source and first pass untouched.
            for p in reversed(published):
                if p.is_dir():
                    shutil.rmtree(p)
                else:
                    p.unlink()
            raise
    print('Status: FINALIZED_AND_VERIFIED')
    print('M6 format conversion: APPROVED')
    print('Final benchmark:', m.relative(DEST))
    print('Local previews:', m.relative(PREVIEWS))
    print('Report:', m.relative(SUMMARY))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f'ERROR: {error}')
        raise SystemExit(1)
