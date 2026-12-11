"""M6: verify final YOLO data and export equivalent Roboflow-style COCO data.
Run from the repository root: python -m scripts.preprocessing.convert_benchmark_formats
No model training, source modifications, or split reassignment is performed.
"""
import csv
import hashlib
import json
import math
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / 'data/processed'
SOURCE = PROCESSED / 'benchmark_final'
DEST = PROCESSED / 'benchmark_coco'
VALIDATION = ROOT / 'results/validation'
REPORT = ROOT / 'results/conversion'
SUMMARY = REPORT / 'format_conversion_summary.json'
MANIFEST = REPORT / 'image_manifest.csv'
DOC = ROOT / 'docs/format_conversion.md'
README = ROOT / 'README.md'
FINAL = VALIDATION / 'benchmark_final_summary.json'
SNAPSHOT = VALIDATION / 'review_dataset_snapshot.csv'
EXCLUSIONS = VALIDATION / 'benchmark_final_exclusions.csv'
DATASETS = ('dataset1', 'dataset2', 'dataset3')
SPLITS = ('train', 'valid', 'test')
NAMES = {0: 'Unripe', 1: 'Ripe'}
CATEGORIES = [{'id': k + 1, 'name': v, 'supercategory': 'ripeness'} for k, v in NAMES.items()]
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}
EPS = 1e-6
FIELDS = ['dataset', 'split', 'image_id', 'yolo_image', 'yolo_label', 'coco_image',
          'coco_annotation', 'width', 'height', 'image_sha256', 'label_sha256',
          'objects', 'unripe', 'ripe']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rel(path):
    return path.relative_to(ROOT).as_posix()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.write_bytes((json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8'))


def mapped_path(value, dataset, split, kind):
    p = Path(value)
    prefix = Path('data/processed') / dataset / split / kind
    require(p.parent == prefix and p.name not in ('', '.', '..'), f'Unexpected snapshot path: {value}')
    return SOURCE / dataset / split / kind / p.name


def inventory():
    final = read_json(FINAL)
    require(final['status'] == 'FINALIZED_AND_VERIFIED' and final['approved_for_format_conversion'] is True,
            'M5 is not approved for conversion.')
    require(final['destination'] == rel(SOURCE), 'Unexpected M5 destination.')
    require(final['totals']['test_images_excluded'] == 0 and final['totals']['remaining_confirmed_cross_split_pairs'] == 0,
            'M5 integrity conditions failed.')
    hashes = {rel(p): sha(p) for p in (FINAL, SNAPSHOT, EXCLUSIONS)}
    require(hashes[rel(SNAPSHOT)] == final['input_artifact_sha256'][rel(SNAPSHOT)], 'Snapshot SHA-256 mismatch.')
    require(hashes[rel(EXCLUSIONS)] == final['output_artifact_sha256'][rel(EXCLUSIONS)], 'Exclusion SHA-256 mismatch.')
    rows = read_csv(SNAPSHOT)
    by_image = {r['image_path']: r for r in rows}
    require(len(by_image) == len(rows) == final['totals']['before']['images'], 'Invalid snapshot inventory.')
    excluded_rows = read_csv(EXCLUSIONS)
    excluded = {r['image_path'] for r in excluded_rows}
    require(len(excluded) == len(excluded_rows) == final['totals']['excluded']['images'], 'Invalid exclusion inventory.')
    require(excluded <= set(by_image), 'Unknown exclusion path.')
    require(all(by_image[p]['split'] != 'test' for p in excluded), 'Test exclusion found.')
    grouped = defaultdict(list)
    for p, row in sorted(by_image.items()):
        if p not in excluded:
            require(row['dataset'] in DATASETS and row['split'] in SPLITS, f'Invalid split: {p}')
            grouped[row['dataset'], row['split']].append(row)
    require(sum(map(len, grouped.values())) == final['totals']['after']['images'], 'Retained image count mismatch.')
    return final, grouped, hashes


def verify_yaml(dataset):
    config = yaml.safe_load((SOURCE / dataset / 'data.yaml').read_text(encoding='utf-8'))
    expected = {'train': 'train/images', 'val': 'valid/images', 'test': 'test/images', 'nc': 2, 'names': NAMES}
    require(isinstance(config, dict) and all(config.get(k) == v for k, v in expected.items()) and 'path' not in config,
            f'Unexpected YOLO YAML for {dataset}.')


def actual_files(directory):
    require(directory.is_dir(), f'Missing directory: {directory}')
    children = list(directory.iterdir())
    require(all(p.is_file() and not p.is_symlink() for p in children), f'Unexpected entry: {directory}')
    return set(children)


def parse_yolo(path):
    boxes = []
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        location = f'{path}:{number}'
        require(len(parts) == 5, f'Invalid YOLO annotation: {location}')
        cls = int(parts[0])
        x, y, w, h = map(float, parts[1:])
        require(cls in NAMES and all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y, w, h)) and w > 0 and h > 0,
                f'Invalid class or coordinates: {location}')
        corners = (x-w/2, y-h/2, x+w/2, y+h/2)
        require(all(-EPS <= v <= 1+EPS for v in corners), f'Out-of-bounds box: {location}')
        boxes.append((cls, (x, y, w, h), corners))
    require(bool(boxes), f'Empty label: {path}')
    return boxes


def convert_box(box, width, height):
    cls, original, corners = box
    clipped = tuple(max(0.0, min(1.0, v)) for v in corners)
    x1, y1, x2, y2 = clipped
    x, y, w, h = x1*width, y1*height, (x2-x1)*width, (y2-y1)*height
    require(w > 0 and h > 0, 'Degenerate COCO box.')
    recovered = ((x+w/2)/width, (y+h/2)/height, w/width, h/height)
    error = max(abs(a-b) for a, b in zip(original, recovered))
    require(error <= EPS + 1e-12, 'YOLO-to-COCO round-trip exceeded tolerance.')
    return [x, y, w, h], clipped != corners, error


def verify_coco(path, target_dir, expected_images, expected_annotations):
    data = read_json(path)
    require(data['categories'] == CATEGORIES, f'Incorrect COCO taxonomy: {path}')
    require(data['images'] == expected_images and data['annotations'] == expected_annotations,
            f'COCO serialization mismatch: {path}')
    ids = {i['id']: i for i in data['images']}
    require(len(ids) == len(data['images']), 'Duplicate image ID.')
    require(len({a['id'] for a in data['annotations']}) == len(data['annotations']), 'Duplicate annotation ID.')
    require({i['file_name'] for i in ids.values()} == {p.name for p in target_dir.iterdir() if p != path},
            'COCO image inventory mismatch.')
    annotated = set()
    for a in data['annotations']:
        require(a['image_id'] in ids and a['category_id'] in (1, 2), 'Invalid COCO foreign key.')
        i = ids[a['image_id']]
        x, y, w, h = a['bbox']
        require(all(math.isfinite(v) for v in (x, y, w, h)) and x >= 0 and y >= 0 and w > 0 and h > 0 and
                x+w <= i['width']+1e-7 and y+h <= i['height']+1e-7 and a['area'] == w*h and a['iscrowd'] == 0,
                'Invalid COCO geometry.')
        annotated.add(a['image_id'])
    require(annotated == set(ids), 'Missing COCO annotations.')


def convert(stage, final, grouped):
    image_id = annotation_id = clipped_total = 0
    max_error = 0.0
    manifest, datasets, annotation_hashes = [], {}, {}
    totals = Counter()
    seen_image_hashes = set()
    for dataset in DATASETS:
        verify_yaml(dataset)
        datasets[dataset] = {}
        for split in SPLITS:
            rows = grouped[dataset, split]
            expected = final['datasets'][dataset][split]['after']
            require(len(rows) == expected['images'], f'M5 split count mismatch: {dataset}/{split}')
            target = stage / dataset / split
            target.mkdir(parents=True)
            source = SOURCE / dataset / split
            pairs = [(row, mapped_path(row['image_path'], dataset, split, 'images'),
                      mapped_path(row['label_path'], dataset, split, 'labels')) for row in rows]
            require(len({p for _, p, _ in pairs}) == len(pairs) and len({p for _, _, p in pairs}) == len(pairs), 'Duplicate sample path.')
            require(actual_files(source/'images') == {p for _, p, _ in pairs}, f'YOLO image inventory mismatch: {source}')
            require(actual_files(source/'labels') == {p for _, _, p in pairs}, f'YOLO label inventory mismatch: {source}')
            images, annotations, counts = [], [], Counter()
            for row, image, label in pairs:
                require(image.suffix.lower() in EXTENSIONS and label.suffix.lower() == '.txt' and image.stem == label.stem,
                        f'Invalid image-label pair: {image}')
                image_hash, label_hash = sha(image), sha(label)
                require(image_hash == row['image_sha256'] and label_hash == row['label_sha256'], f'M5 byte mismatch: {image}')
                require(image_hash not in seen_image_hashes, f'Exact duplicate image: {image}')
                seen_image_hashes.add(image_hash)
                with Image.open(image) as im:
                    width, height = im.size
                    require(im.getexif().get(274, 1) == 1 and width > 0 and height > 0, f'Unexpected image geometry: {image}')
                    im.verify()
                boxes = parse_yolo(label)
                class_counts = Counter(box[0] for box in boxes)
                require((len(boxes), class_counts[0], class_counts[1]) == tuple(int(row[k]) for k in ('object_count','unripe_objects','ripe_objects')),
                        f'Annotation count mismatch: {label}')
                image_id += 1
                images.append({'id': image_id, 'file_name': image.name, 'width': width, 'height': height})
                for box in boxes:
                    bbox, clipped, error = convert_box(box, width, height)
                    clipped_total += int(clipped)
                    max_error = max(max_error, error)
                    annotation_id += 1
                    annotations.append({'id': annotation_id, 'image_id': image_id, 'category_id': box[0]+1,
                                        'bbox': bbox, 'area': bbox[2]*bbox[3], 'iscrowd': 0, 'segmentation': []})
                copy = target / image.name
                shutil.copyfile(image, copy)
                require(sha(copy) == image_hash, f'COCO copy SHA-256 mismatch: {copy}')
                require(sha(label) == label_hash, f'Source label changed: {label}')
                counts.update({'images': 1, 'objects': len(boxes), 'unripe': class_counts[0], 'ripe': class_counts[1]})
                manifest.append({'dataset': dataset, 'split': split, 'image_id': image_id, 'yolo_image': rel(image),
                                 'yolo_label': rel(label), 'coco_image': rel(DEST/dataset/split/image.name),
                                 'coco_annotation': rel(DEST/dataset/split/'_annotations.coco.json'), 'width': width, 'height': height,
                                 'image_sha256': image_hash, 'label_sha256': label_hash, 'objects': len(boxes),
                                 'unripe': class_counts[0], 'ripe': class_counts[1]})
            require(dict(counts) == expected and counts['unripe'] > 0 and counts['ripe'] > 0,
                    f'M5 count or class coverage mismatch: {dataset}/{split}: {dict(counts)}')
            annotation_path = target / '_annotations.coco.json'
            write_json(annotation_path, {'info': {'description': 'Oil palm ripeness benchmark; detection only'}, 'licenses': [],
                                         'images': images, 'annotations': annotations, 'categories': CATEGORIES})
            verify_coco(annotation_path, target, images, annotations)
            annotation_hashes[rel(DEST/dataset/split/annotation_path.name)] = sha(annotation_path)
            datasets[dataset][split] = dict(counts)
            totals.update(counts)
            print(f'{dataset}/{split}: {counts["images"]} images, {counts["objects"]} objects | VERIFIED', flush=True)
    require(dict(totals) == final['totals']['after'], 'Global M5 count mismatch.')
    require(image_id == totals['images'] and annotation_id == totals['objects'], 'Global ID mismatch.')
    return manifest, datasets, dict(totals), annotation_hashes, clipped_total, max_error


def make_doc(summary):
    t = summary['totals']
    lines = ['# M6 — YOLO and COCO Format Conversion', '',
             'The M5 benchmark remains the canonical YOLO dataset. M6 exports a separate COCO detection dataset without changing splits, classes, or source labels.', '',
             '| Format | Local root | Models |', '|---|---|---|',
             f'| YOLO | `{rel(SOURCE)}/` | YOLOv8 / YOLO11 |', f'| COCO | `{rel(DEST)}/` | RF-DETR |', '',
             'Each COCO domain contains `train`, `valid`, and `test` directories. Each split contains the original image files and `_annotations.coco.json`.', '',
             '| Class | YOLO ID | COCO category ID |', '|---|---:|---:|', '| Unripe | 0 | 1 |', '| Ripe | 1 | 2 |', '',
             'Use the explicit class mapping when comparing predictions. COCO category IDs are not necessarily model output indices. Pin the model versions and verify loader/prediction mappings in M9.', '',
             'YOLO normalized center-width-height is converted to COCO pixel top-left-width-height using the stored image dimensions. Area is bounding-box width times height. No segmentation masks are inferred. Tiny boundary overflow within 1e-6 normalized units is clipped; round-trip error must remain within that tolerance.', '',
             '| Dataset | Split | Images | Unripe | Ripe | Objects |', '|---|---|---:|---:|---:|---:|']
    for d in DATASETS:
        for s in SPLITS:
            c = summary['datasets'][d][s]
            lines.append(f'| {d} | {s} | {c["images"]} | {c["unripe"]} | {c["ripe"]} | {c["objects"]} |')
    lines += [f'| **Total** | | **{t["images"]}** | **{t["unripe"]}** | **{t["ripe"]}** | **{t["objects"]}** |', '',
              '## Reproduction', '', 'Run from the repository root after recreating the M5 final dataset:', '', '```bash',
              'python -m pip install pillow pyyaml', 'python -m scripts.preprocessing.convert_benchmark_formats', '```', '',
              'Generated images and COCO annotations remain local under `data/processed/`. The tracked manifest links each image to both formats. The conversion does not authorize final model training; M7 must establish source-only validation and held-out domain isolation, and account for capture provenance where available.', '',
              '- [Conversion summary](../results/conversion/format_conversion_summary.json)',
              '- [Image manifest](../results/conversion/image_manifest.csv)',
              '- [M5 validation report](dataset_validation_report.md)',
              '- [RF-DETR dataset formats](https://rfdetr.roboflow.com/latest/learn/train/dataset-formats/)', '']
    return '\n'.join(lines)


def update_readme(text):
    marker = '## Model-Specific Dataset Formats'
    if marker not in text:
        require('## Models' in text, 'README Models heading missing.')
        section = (marker + '\n\n'
                   'Use `data/processed/benchmark_final/` for YOLOv8 and YOLO11, and '
                   '`data/processed/benchmark_coco/` for RF-DETR. Both formats contain identical image samples and equivalent bounding boxes. '
                   'See [Format Conversion](docs/format_conversion.md) for setup, class IDs, and verification.\n\n')
        text = text.replace('## Models', section + '## Models', 1)
    text = text.replace('| M6 | YOLO and COCO Format Conversion | Pending |', '| M6 | YOLO and COCO Format Conversion | Completed |')
    text = text.replace('- [ ] Model-specific annotation conversion.', '- [x] Model-specific annotation conversion.')
    return text


def main():
    require(not DEST.exists(), f'COCO destination already exists: {DEST}. Refusing to overwrite.')
    final, grouped, input_hashes = inventory()
    require(SOURCE.is_dir(), 'Final benchmark directory is missing. Recreate M5 first.')
    readme_before = README.read_bytes()
    readme_text = update_readme(README.read_text(encoding='utf-8'))
    REPORT.mkdir(parents=True, exist_ok=True)
    DOC.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='m6_', dir=PROCESSED) as dataset_tmp, TemporaryDirectory(prefix='m6_reports_', dir=ROOT) as report_tmp:
        stage = Path(dataset_tmp)/'benchmark_coco'
        stage.mkdir()
        tmp = Path(report_tmp)
        manifest, datasets, totals, hashes, clipped, error = convert(stage, final, grouped)
        with (tmp/MANIFEST.name).open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n')
            writer.writeheader()
            writer.writerows(manifest)
        summary = {'stage': 'M6', 'status': 'CONVERTED_AND_VERIFIED', 'source': rel(SOURCE), 'destination': rel(DEST),
                   'input_artifact_sha256': input_hashes, 'class_mapping': [{'name': name, 'yolo_id': k, 'coco_id': k+1} for k,name in NAMES.items()],
                   'datasets': datasets, 'totals': totals, 'annotation_json_files': len(hashes), 'coco_annotation_sha256': hashes,
                   'image_manifest_sha256': sha(tmp/MANIFEST.name), 'boundary_clipped_boxes': clipped,
                   'max_normalized_roundtrip_error': error, 'roundtrip_tolerance': EPS,
                   'image_hashes_verified': True, 'source_labels_verified': True, 'split_membership_preserved': True,
                   'source_dataset_modified': False, 'approved_for_experiment_setup': True,
                   'approved_for_final_benchmark_training': False, 'model_loader_smoke_test_completed': False}
        write_json(tmp/SUMMARY.name, summary)
        (tmp/DOC.name).write_bytes(make_doc(summary).encode('utf-8'))
        (tmp/README.name).write_bytes(readme_text.encode('utf-8'))
        for name, digest in input_hashes.items():
            require(sha(ROOT/name) == digest, f'M5 input changed: {name}')
        require(README.read_bytes() == readme_before, 'README changed during conversion.')
        require(not DEST.exists(), 'COCO destination appeared during conversion.')
        publications = [(tmp/MANIFEST.name, MANIFEST), (tmp/SUMMARY.name, SUMMARY), (tmp/DOC.name, DOC)]
        # Permit reproduction on a fresh clone with already tracked reports, if identical.
        for staged, dest in publications:
            if dest.exists():
                require(staged.read_text(encoding='utf-8') == dest.read_text(encoding='utf-8'), f'Existing report differs: {dest}; refusing overwrite.')
        created = []
        try:
            stage.rename(DEST)
            created.append(DEST)
            for staged, dest in publications:
                if not dest.exists():
                    staged.rename(dest)
                    created.append(dest)
            if readme_text != readme_before.decode('utf-8').replace('\r\n','\n'):
                os.replace(tmp/README.name, README)
        except Exception:
            for path in reversed(created):
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
            raise
    print('\nM6 FORMAT CONVERSION SUMMARY')
    print(json.dumps(totals, indent=2))
    print(f'COCO annotation files: {len(hashes)}')
    print(f'Boundary-clipped boxes: {clipped}')
    print(f'Max normalized round-trip error: {error:.12g}')
    print('Source dataset modified: False')
    print('Status: CONVERTED_AND_VERIFIED')
    print('M7 experiment setup: APPROVED')
    print(f'YOLO: {rel(SOURCE)}')
    print(f'COCO: {rel(DEST)}')
    print(f'Report: {rel(SUMMARY)}')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        print(f'[ERROR] {exc}')
        raise SystemExit(1)
