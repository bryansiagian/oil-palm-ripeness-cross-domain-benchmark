"""M5.6: plan and apply confirmed leakage mitigation without editing source data."""
import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.preprocessing.common import (
    IMAGE_EXTENSIONS, parse_annotation, create_dataset_yaml,
)

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data/processed'
DEST = SOURCE / 'benchmark'
REPORT = ROOT / 'results/validation'
FINAL = REPORT / 'final_review_summary.json'
SNAPSHOT = REPORT / 'review_dataset_snapshot.csv'
CONFIRMED = REPORT / 'confirmed_leakage_pairs.csv'
QUEUE = REPORT / 'leakage_review_queue.csv'
DECISIONS = REPORT / 'leakage_review_decisions.csv'
SUMMARY = REPORT / 'leakage_mitigation_summary.json'
MANIFEST = REPORT / 'leakage_exclusion_manifest.csv'
BRIDGES = REPORT / 'leakage_bridge_candidates.csv'
DATASETS = ('dataset1', 'dataset2', 'dataset3')
SPLITS = ('train', 'valid', 'test')
RANK = {s: i for i, s in enumerate(SPLITS)}
FIELDS = ['dataset', 'split', 'image_path', 'label_path', 'image_sha256',
          'label_sha256', 'object_count', 'unripe_objects', 'ripe_objects',
          'component_id', 'retained_split', 'reason']
BRIDGE_FIELDS = ['review_id', 'image_a', 'image_b', 'excluded_image',
                 'retained_image', 'higher_split', 'hamming_distance']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=4) + '\n', encoding='utf-8')


def pair_key(a, b):
    return hashlib.sha256('\n'.join(sorted((a, b))).encode('utf-8')).hexdigest()


def verify_artifacts(final):
    require(final['review_validation_status'] == 'PASSED' and
            final['approved_for_mitigation_planning'] is True,
            'Final review is not approved for mitigation planning.')
    hashes = {**final['input_artifact_sha256'], **final['output_artifacts']}
    for path in (SNAPSHOT, CONFIRMED, QUEUE, DECISIONS):
        require(relative(path) in hashes, f'Missing artifact hash: {path}')
    for name, expected in hashes.items():
        path = (ROOT / name).resolve()
        require(path.is_relative_to(REPORT.resolve()), f'Unsafe artifact path: {name}')
        require(sha(path) == expected, f'Artifact changed: {name}. Re-run final review validation.')
    return hashes


def label_counts(path):
    counts = Counter()
    seen = set()
    for line_number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        cls, coords = parse_annotation(line, path, line_number)
        require(cls in (0, 1), f'Unexpected class ID: {path}')
        key = (cls, *map(float, coords))
        require(key not in seen, f'Duplicate bounding box: {path}')
        seen.add(key)
        counts[cls] += 1
    require(sum(counts.values()) > 0, f'Empty label: {path}')
    return (sum(counts.values()), counts[0], counts[1])


def load_snapshot(final):
    index = {}
    labels = set()
    for row in read_csv(SNAPSHOT):
        d, s = row['dataset'], row['split']
        require(d in DATASETS and s in SPLITS, f'Unexpected dataset/split: {d}/{s}')
        im, lab = ROOT / row['image_path'], ROOT / row['label_path']
        base = SOURCE / d / s
        require(im.parent == base / 'images' and lab.parent == base / 'labels'
                and im.stem == lab.stem and im.suffix.lower() in IMAGE_EXTENSIONS
                and lab.suffix.lower() == '.txt', f'Invalid snapshot paths: {im}, {lab}')
        require(im.resolve().parent == (base / 'images').resolve()
                and lab.resolve().parent == (base / 'labels').resolve(), 'Unexpected symlink target.')
        require(row['image_path'] not in index and row['label_path'] not in labels,
                'Duplicate snapshot path.')
        for field in ('object_count', 'unripe_objects', 'ripe_objects'):
            row[field] = int(row[field])
        index[row['image_path']] = row
        labels.add(row['label_path'])
    require(len(index) == final['dataset_snapshot']['images'] == final['dataset_snapshot']['labels'],
            'Snapshot image/label count mismatch.')
    # Detect any missing or added source files, not just changed indexed bytes.
    for d in DATASETS:
        for s in SPLITS:
            base = SOURCE / d / s
            expected_images = {p for p, r in index.items() if r['dataset'] == d and r['split'] == s}
            expected_labels = {r['label_path'] for r in index.values() if r['dataset'] == d and r['split'] == s}
            for folder, expected in [('images', expected_images), ('labels', expected_labels)]:
                directory = base / folder
                actual = {relative(p) for p in directory.iterdir() if p.is_file()}
                require(all(p.is_file() and not p.is_symlink() for p in directory.iterdir()),
                        f'Unexpected entry: {directory}')
                require(actual == expected, f'Source file set changed: {directory}')
    return index


def verify_source(index):
    print('Verifying source images and annotations...')
    for i, row in enumerate(index.values(), 1):
        image, label = ROOT / row['image_path'], ROOT / row['label_path']
        require(sha(image) == row['image_sha256'], f'Image changed: {image}')
        require(sha(label) == row['label_sha256'], f'Label changed: {label}')
        expected = tuple(row[k] for k in ('object_count', 'unripe_objects', 'ripe_objects'))
        require(label_counts(label) == expected, f'Annotation count mismatch: {label}')
        if i % 1000 == 0 or i == len(index):
            print(f'  Verified: {i}/{len(index)}')


def confirmed_graph(index, final):
    adjacency = defaultdict(set)
    edges = set()
    for row in read_csv(CONFIRMED):
        a, b = row['image_a'], row['image_b']
        require(a in index and b in index and a != b, 'Invalid confirmed pair endpoint.')
        require(row['review_status'] == 'confirmed' and row['pair_key'] == pair_key(a, b),
                'Invalid confirmed decision.')
        for side, path in [('a', a), ('b', b)]:
            meta = index[path]
            require(row[f'dataset_{side}'] == meta['dataset'] and row[f'split_{side}'] == meta['split']
                    and row[f'label_{side}'] == meta['label_path']
                    and row[f'sha256_{side}'] == meta['image_sha256'], 'Confirmed pair metadata mismatch.')
        require(index[a]['dataset'] == index[b]['dataset'],
                'Cross-dataset leakage needs a separate domain policy; stopping.')
        require(index[a]['split'] != index[b]['split'], 'Unexpected same-split confirmed edge.')
        edge = tuple(sorted((a, b)))
        require(edge not in edges, 'Duplicate confirmed edge.')
        edges.add(edge)
        adjacency[a].add(b)
        adjacency[b].add(a)
    require(len(edges) == final['totals']['confirmed'], 'Confirmed edge count mismatch.')
    require(len(adjacency) == final['totals']['unique_confirmed_leakage_images'],
            'Confirmed node count mismatch.')
    return adjacency, edges


def plan_exclusions(index, adjacency):
    seen = set()
    components = {}
    exclusions = {}
    for start in sorted(adjacency):
        if start in seen:
            continue
        members = {start}
        seen.add(start)
        stack = [start]
        while stack:
            for neighbor in sorted(adjacency[stack.pop()]):
                if neighbor not in seen:
                    seen.add(neighbor)
                    members.add(neighbor)
                    stack.append(neighbor)
        component_id = f'CONF-{len(components) + 1:06d}'
        highest = max((index[p]['split'] for p in members), key=RANK.get)
        components[component_id] = members
        for p in sorted(members):
            if index[p]['split'] != highest:
                exclusions[p] = {**index[p], 'component_id': component_id,
                                 'retained_split': highest,
                                 'reason': 'confirmed_component_lower_priority_split'}
    return components, exclusions


def find_bridge_candidates(index, exclusions, components):
    """Flag unreviewed same-split edges touching a removed lower-priority image."""
    decisions = {r['pair_key']: r['review_status'] for r in read_csv(DECISIONS)}
    membership = {p: cid for cid, members in components.items() for p in members}
    bridges = []
    rejected_within_component = 0
    for row in read_csv(QUEUE):
        a, b = row['image_a'], row['image_b']
        require(a in index and b in index, 'Unknown queue endpoint.')
        status = decisions.get(pair_key(a, b), 'pending')
        if status == 'rejected' and a in membership and membership[a] == membership.get(b):
            rejected_within_component += 1
        if row['priority'] != 'P4_LOW' or status != 'pending':
            continue
        if (a in exclusions) == (b in exclusions):
            continue
        removed, kept = (a, b) if a in exclusions else (b, a)
        higher = exclusions[removed]['retained_split']
        require(index[removed]['dataset'] == index[kept]['dataset'] and
                index[removed]['split'] == index[kept]['split'], 'Unexpected P4 relation.')
        bridges.append({'review_id': row['review_id'], 'image_a': a, 'image_b': b,
                        'excluded_image': removed, 'retained_image': kept,
                        'higher_split': higher, 'hamming_distance': row['hamming_distance']})
    return bridges, rejected_within_component


def stats(rows):
    return {'images': len(rows), 'objects': sum(r['object_count'] for r in rows),
            'unripe': sum(r['unripe_objects'] for r in rows),
            'ripe': sum(r['ripe_objects'] for r in rows)}


def distribution(index, exclusions):
    result = {}
    for d in DATASETS:
        result[d] = {}
        for s in SPLITS:
            rows = [r for r in index.values() if r['dataset'] == d and r['split'] == s]
            removed = [r for r in rows if r['image_path'] in exclusions]
            kept = [r for r in rows if r['image_path'] not in exclusions]
            before, after = stats(rows), stats(kept)
            require(after['images'] > 0 and after['unripe'] > 0 and after['ripe'] > 0,
                    f'Mitigation would leave empty split or missing class: {d}/{s}')
            result[d][s] = {'before': before, 'excluded': stats(removed), 'after': after,
                            'image_retention_percent': round(100 * after['images'] / before['images'], 2)}
    return result


def build_clean_dataset(stage, index, exclusions):
    for d in DATASETS:
        for s in SPLITS:
            for folder in ('images', 'labels'):
                (stage / d / s / folder).mkdir(parents=True, exist_ok=True)
        create_dataset_yaml(stage / d, {0: 'Unripe', 1: 'Ripe'})
    kept = [r for p, r in index.items() if p not in exclusions]
    print('Copying retained images and labels...')
    for i, row in enumerate(kept, 1):
        for kind in ('image', 'label'):
            src = ROOT / row[f'{kind}_path']
            dst = stage / src.relative_to(SOURCE)
            require(not dst.exists(), f'Destination collision: {dst}')
            shutil.copy2(src, dst)
            require(sha(dst) == row[f'{kind}_sha256'], f'Copy integrity failure: {dst}')
        if i % 1000 == 0 or i == len(kept):
            print(f'  Copied and verified: {i}/{len(kept)}')
    # Exact set check also ensures exclusion pairs are not accidentally copied.
    for d in DATASETS:
        for s in SPLITS:
            rows = [r for r in kept if r['dataset'] == d and r['split'] == s]
            for kind in ('image', 'label'):
                expected = {Path(r[f'{kind}_path']).name for r in rows}
                actual = {p.name for p in (stage / d / s / (kind + 's')).iterdir()}
                require(actual == expected, f'Output file set mismatch: {d}/{s}/{kind}')
    require(len({r['image_sha256'] for r in kept}) == len(kept), 'Exact duplicates in output.')


def print_summary(summary):
    print('\nDATASET RETENTION')
    for d, splits in summary['datasets'].items():
        print(f'\n{d.upper()}')
        for s, row in splits.items():
            before, after = row['before'], row['after']
            print(f"  {s:5} {before['images']:5} -> {after['images']:5} images; "
                  f"Unripe {before['unripe']} -> {after['unripe']}; Ripe {before['ripe']} -> {after['ripe']}")
    for key, value in summary['totals'].items():
        print(f'{key}: {value}')
    print('Status:', summary['status'])
    print('Source dataset modified: False')
    print('Report:', relative(SUMMARY))
    print('Exclusions:', relative(MANIFEST))
    print('Potential same-split bridges:', relative(BRIDGES))
    if summary['dataset_created']:
        print('Benchmark dataset:', relative(DEST))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Create a separate cleaned benchmark after dry run.')
    args = parser.parse_args()
    require(not DEST.exists(), f'Benchmark destination already exists: {DEST}. Refusing overwrite.')
    final = read_json(FINAL)
    hashes = verify_artifacts(final)
    hashes[relative(FINAL)] = sha(FINAL)
    index = load_snapshot(final)
    verify_source(index)
    adjacency, edges = confirmed_graph(index, final)
    components, exclusions = plan_exclusions(index, adjacency)
    remaining = sum(a not in exclusions and b not in exclusions for a, b in edges)
    require(remaining == 0, 'Confirmed leakage edge would remain.')
    require(all(r['split'] != 'test' for r in exclusions.values()), 'Test image selected for exclusion.')
    bridges, contradictions = find_bridge_candidates(index, exclusions, components)
    datasets = distribution(index, exclusions)
    before = stats(list(index.values()))
    after = stats([r for p, r in index.items() if p not in exclusions])
    summary = {
        'stage': 'M5.6', 'policy': 'confirmed_components_test_over_valid_over_train',
        'source': relative(SOURCE), 'destination': relative(DEST),
        'input_artifact_sha256': hashes, 'datasets': datasets,
        'totals': {'confirmed_pairs': len(edges), 'confirmed_images': len(adjacency),
                   'confirmed_components': len(components), 'before': before,
                   'excluded': stats(list(exclusions.values())), 'after': after,
                   'remaining_confirmed_cross_split_pairs': remaining,
                   'test_images_excluded': 0, 'pending_same_split_bridge_pairs': len(bridges),
                   'unique_retained_bridge_images': len({r['retained_image'] for r in bridges}),
                   'rejected_pairs_inside_confirmed_components': contradictions},
        'source_dataset_modified': False,
        'limitations': ['Confirmed edges are visual judgments, not proof of identical images.',
                        'Components are conservative exclusion groups, not identity equivalence classes.',
                        'Pending same-split edges are flagged, not automatically treated as confirmed.',
                        'pHash can miss rotation, cropping and correlated capture sequences.',
                        'Zero retained confirmed edges does not establish zero unknown leakage.'],
    }
    # Deterministic fingerprint binds apply to the exact reviewed dry-run plan.
    fingerprint = hashlib.sha256(json.dumps({**summary, 'exclusions': sorted(exclusions)},
                                            sort_keys=True).encode()).hexdigest()
    summary['plan_sha256'] = fingerprint
    if args.apply:
        previous = read_json(SUMMARY)
        require(previous.get('status') == 'DRY_RUN_COMPLETED' and previous.get('plan_sha256') == fingerprint,
                'Run dry run first or the mitigation plan has changed.')
        require(sha(MANIFEST) == previous['exclusion_manifest_sha256'], 'Dry-run manifest changed.')
        require(sha(BRIDGES) == previous['bridge_candidates_sha256'], 'Dry-run bridge report changed.')
    summary['status'] = 'APPLIED_AND_VERIFIED' if args.apply else 'DRY_RUN_COMPLETED'
    summary['dataset_created'] = args.apply
    summary['output_byte_integrity_verified'] = args.apply
    summary['approved_for_final_benchmark'] = False
    with TemporaryDirectory(prefix='mitigation_', dir=REPORT) as tmp:
        tmp = Path(tmp)
        manifest = tmp / MANIFEST.name
        bridge_report = tmp / BRIDGES.name
        report = tmp / SUMMARY.name
        write_csv(manifest, FIELDS, [exclusions[p] for p in sorted(exclusions)])
        write_csv(bridge_report, BRIDGE_FIELDS, bridges)
        summary['exclusion_manifest_sha256'] = sha(manifest)
        summary['bridge_candidates_sha256'] = sha(bridge_report)
        write_json(report, summary)
        if args.apply:
            # Stage the entire dataset on the same filesystem before publishing.
            with TemporaryDirectory(prefix='benchmark_stage_', dir=SOURCE) as stage_dir:
                stage = Path(stage_dir) / 'benchmark'
                stage.mkdir()
                build_clean_dataset(stage, index, exclusions)
                for name, expected in hashes.items():
                    require(sha(ROOT / name) == expected, f'Input changed: {name}')
                require(not DEST.exists(), 'Benchmark destination appeared during execution.')
                stage.rename(DEST)
                try:
                    manifest.replace(MANIFEST)
                    bridge_report.replace(BRIDGES)
                    report.replace(SUMMARY)
                except Exception:
                    # Roll back only the new dataset created by this invocation.
                    shutil.rmtree(DEST)
                    raise
        else:
            manifest.replace(MANIFEST)
            bridge_report.replace(BRIDGES)
            report.replace(SUMMARY)
    print_summary(summary)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f'ERROR: {error}')
        raise SystemExit(1)
