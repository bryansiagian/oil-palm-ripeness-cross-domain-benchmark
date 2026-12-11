"""M7: prepare six source-only fitting datasets and twelve evaluation cases.
Run from the repo root: python -m scripts.preprocessing.prepare_benchmark_experiments
All generated image/label views are local. No training or test inference is performed.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / 'data/processed'
YOLO = PROCESSED / 'benchmark_final'
COCO = PROCESSED / 'benchmark_coco'
DEST = PROCESSED / 'benchmark_experiments'
M6 = ROOT / 'results/conversion/format_conversion_summary.json'
MANIFEST = ROOT / 'results/conversion/image_manifest.csv'
REPORT = ROOT / 'results/experiments'
PROTOCOL = ROOT / 'configs/experiments/benchmark_protocol.json'
SUMMARY = REPORT / 'experiment_setup_summary.json'
MATRIX = REPORT / 'evaluation_matrix.csv'
CAPTURE = REPORT / 'capture_provenance_audit.json'
DOC = ROOT / 'docs/experimental_protocol.md'
README = ROOT / 'README.md'
DATASETS = ('dataset1', 'dataset2', 'dataset3')
SPLITS = ('train', 'valid', 'test')
NAMES = {0: 'Unripe', 1: 'Ripe'}
CATEGORIES = [{'id': k+1, 'name': v, 'supercategory': 'ripeness'} for k, v in NAMES.items()]
MODELS = ['rfdetr', 'yolo11', 'yolov8']
KEYS = ('images', 'objects', 'unripe', 'ripe')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rel(path):
    return path.relative_to(ROOT).as_posix()


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def lf_sha(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def count(rows):
    return {'images': len(rows), **{k: sum(int(r[k]) for r in rows) for k in KEYS[1:]}}


def safe_manifest_path(value, expected_parent):
    p = ROOT / value
    require(p.parent == expected_parent and p.name not in ('', '.', '..') and p.is_file() and not p.is_symlink(),
            f'Invalid or missing manifest path: {value}')
    require(p.resolve().parent == expected_parent.resolve(), f'Path escapes expected directory: {p}')
    return p


def load_inputs():
    summary = read_json(M6)
    require(summary['status'] == 'CONVERTED_AND_VERIFIED' and summary['approved_for_experiment_setup'] is True,
            'M6 is not ready.')
    require(summary['source'] == rel(YOLO) and summary['destination'] == rel(COCO), 'Unexpected M6 roots.')
    require(summary['class_mapping'] == [{'name': v, 'yolo_id': k, 'coco_id': k+1} for k,v in NAMES.items()], 'Class mapping mismatch.')
    # M6 wrote LF CSV. Git on Windows may check it out with CRLF.
    require(lf_sha(MANIFEST) == summary['image_manifest_sha256'], 'M6 image manifest digest mismatch (LF-normalized).')
    with MANIFEST.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    require(count(rows) == summary['totals'], 'M6 totals mismatch.')
    grouped = defaultdict(list)
    seen_ids, seen_hashes, seen_paths = set(), set(), set()
    coco_data = {}
    for r in rows:
        d, s = r['dataset'], r['split']
        require(d in DATASETS and s in SPLITS, 'Invalid manifest domain/split.')
        iid = int(r['image_id'])
        require(iid > 0 and iid not in seen_ids and r['image_sha256'] not in seen_hashes, 'Duplicate image ID or hash.')
        seen_ids.add(iid); seen_hashes.add(r['image_sha256'])
        require(int(r['objects']) == int(r['unripe']) + int(r['ripe']) > 0, 'Invalid class counts.')
        require(int(r['width']) > 0 and int(r['height']) > 0, 'Invalid dimensions.')
        yi = safe_manifest_path(r['yolo_image'], YOLO/d/s/'images')
        yl = safe_manifest_path(r['yolo_label'], YOLO/d/s/'labels')
        ci = safe_manifest_path(r['coco_image'], COCO/d/s)
        require(yi.name == ci.name and yi.stem == yl.stem, f'Image-label pairing mismatch: {yi}')
        require(r['coco_annotation'] == rel(COCO/d/s/'_annotations.coco.json'), 'Unexpected COCO annotation path.')
        for p in (yi, yl, ci):
            require(p not in seen_paths, f'Duplicate manifest path: {p}'); seen_paths.add(p)
        require(sha(yi) == r['image_sha256'] and sha(ci) == r['image_sha256'] and sha(yl) == r['label_sha256'],
                f'M6 sample bytes changed: {yi}')
        grouped[d,s].append(r)
    all_ann_ids = set()
    for d in DATASETS:
        for s in SPLITS:
            group = grouped[d,s]
            require(count(group) == summary['datasets'][d][s] and group, f'Split mismatch: {d}/{s}')
            p = COCO/d/s/'_annotations.coco.json'
            require(sha(p) == summary['coco_annotation_sha256'][rel(p)], f'COCO annotation digest mismatch: {p}')
            data = read_json(p)
            require(data['categories'] == CATEGORIES, f'COCO categories mismatch: {p}')
            ims = {i['id']: i for i in data['images']}
            require(len(ims) == len(data['images']) and set(ims) == {int(r['image_id']) for r in group}, 'COCO image inventory mismatch.')
            anns = defaultdict(list)
            for a in data['annotations']:
                require(a['id'] not in all_ann_ids and a['image_id'] in ims and a['category_id'] in (1,2), 'Invalid COCO annotation ID/reference.')
                all_ann_ids.add(a['id']); anns[a['image_id']].append(a)
            for r in group:
                iid = int(r['image_id']); im = ims[iid]
                require(im['file_name'] == Path(r['coco_image']).name and (im['width'], im['height']) == (int(r['width']),int(r['height'])), 'COCO image metadata mismatch.')
                c = Counter(a['category_id'] for a in anns[iid])
                require((c[1], c[2]) == (int(r['unripe']), int(r['ripe'])), 'COCO per-image class count mismatch.')
            coco_data[d,s] = (ims, anns)
            print(f'{d}/{s}: {len(group)} images verified', flush=True)
    return summary, grouped, coco_data


def capture_audit(grouped):
    # Filename-based proxies only, not verified video/tree/FFB identities.
    groups = defaultdict(Counter)
    unparsed = 0
    for s in SPLITS:
        for r in grouped['dataset1',s]:
            n = Path(r['yolo_image']).name
            m = re.match(r'^(.+?)--\d+', n, flags=re.I)
            if m:
                groups[m.group(1).lower()][s] += 1
            else:
                unparsed += 1
    mixed = {k: dict(v) for k,v in sorted(groups.items()) if len(v)>1}
    return {'status': 'PROXY_AUDIT_COMPLETED', 'verified_capture_ids_available': False,
            'dataset1': {'method': 'filename prefix before -- followed by frame number (unverified capture proxy)',
                         'proxy_groups': len(groups), 'mixed_split_proxy_groups': len(mixed), 'unparsed_images': unparsed,
                         'mixed_groups': mixed,
                         'original_split_group_independence_established': False},
            'dataset2': {'method': 'generic frame indices; no verified video/tree mapping in M6 manifest', 'capture_group_independence_established': False},
            'dataset3': {'method': 'generated annotation filenames; no verified capture identity in M6 manifest', 'capture_group_independence_established': False},
            'policy': 'Preserve M5 splits; report image-level results as such. Do not claim capture-disjoint in-domain generalization. If provenance becomes available, conduct a separate group-held-out sensitivity experiment before stronger claims.',
            'sources': ['https://doi.org/10.1038/s41597-023-01958-x', 'https://doi.org/10.1038/s41597-025-05227-x']}


def build_plan(grouped):
    fits, evaluations = [], []
    for d in DATASETS:
        short = 'd'+d[-1]
        for mode, sources, targets in [('single', [d], list(DATASETS)), ('lodo', [x for x in DATASETS if x!=d], [d])]:
            tid = f'{mode}_{short}'
            train = [r for x in sources for r in grouped[x,'train']]
            valid = [r for x in sources for r in grouped[x,'valid']]
            htrain, hvalid = ({r['image_sha256'] for r in g} for g in (train,valid))
            require(not htrain & hvalid, 'Training-validation leakage by hash.')
            fit = {'training_id': tid, 'source_domains': sources, 'held_out_domain': d if mode=='lodo' else None,
                   'train': count(train), 'valid': count(valid),
                   'yolo_data': rel(DEST/tid/'yolo/data.yaml'), 'rfdetr_dataset_dir': rel(DEST/tid/'coco'),
                   'training_test_split_present': False, 'checkpoint_selection': 'source validation mAP50-95 only'}
            fits.append(fit)
            for target in targets:
                test = grouped[target,'test']; ht = {r['image_sha256'] for r in test}
                require(not ht & (htrain|hvalid), 'Fit-test overlap by hash.')
                require(mode!='lodo' or target not in sources, 'LODO target in source.')
                kind = 'lodo' if mode=='lodo' else ('in_domain' if target==d else 'cross_domain')
                evaluations.append({'evaluation_id': f'{tid}_test_d{target[-1]}', 'training_id': tid, 'evaluation_type': kind,
                                    'target_domain': target, 'test_images': len(test), 'test_objects': count(test)['objects'],
                                    'test_unripe': count(test)['unripe'], 'test_ripe': count(test)['ripe'],
                                    'test_yolo_images': rel(YOLO/target/'test/images'),
                                    'test_yolo_labels': rel(YOLO/target/'test/labels'),
                                    'test_coco_annotations': rel(COCO/target/'test/_annotations.coco.json')})
    require(len(fits)==6 and len(evaluations)==12, 'Experiment matrix mismatch.')
    return fits, evaluations


def place(src, dst, digest, copy_only, methods):
    require(not dst.exists(), f'Filename collision: {dst}')
    if not copy_only:
        try:
            os.link(src, dst)
        except OSError:
            pass
        else:
            require(os.path.samefile(src, dst), 'Hardlink verification failed.')
            methods['hardlinks'] += 1
            return
    shutil.copyfile(src, dst)
    require(sha(dst) == digest, f'Copy digest mismatch: {dst}')
    methods['copies'] += 1


def build_views(stage, fits, grouped, coco_data, copy_only):
    methods = Counter()
    for fit in fits:
        tid = fit['training_id']
        for split in ('train','valid'):
            ydir = stage/tid/'yolo'/split; cdir = stage/tid/'coco'/split
            (ydir/'images').mkdir(parents=True); (ydir/'labels').mkdir(); cdir.mkdir(parents=True)
            images, anns, selected = [], [], []
            for d in fit['source_domains']:
                ims, by_image = coco_data[d,split]
                for r in grouped[d,split]:
                    iid = int(r['image_id']); selected.append(r)
                    name = d+'__'+Path(r['yolo_image']).name
                    label = Path(name).with_suffix('.txt').name
                    place(ROOT/r['yolo_image'], ydir/'images'/name, r['image_sha256'], copy_only, methods)
                    place(ROOT/r['yolo_label'], ydir/'labels'/label, r['label_sha256'], copy_only, methods)
                    place(ROOT/r['coco_image'], cdir/name, r['image_sha256'], copy_only, methods)
                    images.append({**ims[iid], 'file_name': name}); anns.extend(by_image[iid])
            require(count(selected)==fit[split] and len(anns)==fit[split]['objects'], 'Fit view count mismatch.')
            require(len({i['id'] for i in images})==len(images) and len({a['id'] for a in anns})==len(anns), 'Duplicate pooled COCO IDs.')
            c = Counter(a['category_id'] for a in anns)
            require((c[1],c[2]) == (fit[split]['unripe'],fit[split]['ripe']), 'Pooled COCO taxonomy mismatch.')
            p = cdir/'_annotations.coco.json'
            p.write_bytes(json_bytes({'info': {'description': f'M7 {tid} {split}; source domains only'}, 'licenses': [], 'images': images, 'annotations': anns, 'categories': CATEGORIES}))
            require(read_json(p)['annotations']==anns, 'COCO round-trip mismatch.')
            require({x.name for x in (ydir/'images').iterdir()}=={i['file_name'] for i in images}, 'YOLO fit image inventory mismatch.')
            require({x.name for x in (ydir/'labels').iterdir()}=={Path(i['file_name']).with_suffix('.txt').name for i in images}, 'YOLO fit label inventory mismatch.')
            require({x.name for x in cdir.iterdir()}=={i['file_name'] for i in images}|{p.name}, 'COCO fit inventory mismatch.')
        config = {'path': (DEST/tid/'yolo').as_posix(), 'train':'train/images', 'val':'valid/images', 'nc':2, 'names':NAMES}
        (stage/tid/'yolo/data.yaml').write_text(yaml.safe_dump(config, sort_keys=False),encoding='utf-8')
        require(not (stage/tid/'yolo/test').exists() and not (stage/tid/'coco/test').exists(), 'Test data in fitting view.')
        print(f"{tid}: train={fit['train']['images']} valid={fit['valid']['images']} | READY",flush=True)
    return dict(methods)


def document(fits, evaluations, capture):
    lines = ['# M7 — Experimental Split and LODO Protocol', '',
             'Use the M5 image-level splits and M6 equivalent annotations. No new random split is performed. A single checkpoint per model, source configuration and seed is reused for all assigned test domains.', '',
             '| Training ID | Source domains | Train images | Validation images | Test domains |','|---|---|---:|---:|---|']
    for f in fits:
        targets = [e['target_domain'] for e in evaluations if e['training_id']==f['training_id']]
        lines.append(f"| `{f['training_id']}` | {', '.join(f['source_domains'])} | {f['train']['images']} | {f['valid']['images']} | {', '.join(targets)} |")
    lines += ['', 'Six fits and twelve test evaluations per architecture per seed: 3 in-domain, 6 directed cross-domain and 3 LODO. With RF-DETR, YOLO11 and YOLOv8, the minimum is 18 fits and 36 test evaluations for a single seed/variant.', '',
              '## Isolation rules', '', '- Fit and checkpoint selection use source train and source validation only. LODO excludes the target domain completely from fitting and tuning. No source test is used for fitting, either.',
              '- Evaluate the fixed checkpoint only against the listed target test split. Do not tune on these results. Reset to the same declared pretrained initialization for each independent fit; never reuse a fine-tuned checkpoint from another source configuration.',
              '- Local fit views contain only train and valid. For RF-DETR, disable automatic test evaluation (`run_test=False` in supported versions); M9 must verify the pinned API. For YOLO, never interpret validation fallback as test performance. M8 uses the explicit evaluation matrix and canonical test annotations.',
              '- Models share image identities, classes and split membership. Use the same declared seed(s), evaluation policy, hardware and comparable training budget. Record architecture variants, preprocessing, hyperparameters, software versions, and checkpoint selection in M9. Single-seed results are descriptive, not uncertainty estimates.',
              '- Report LODO per held-out domain. For directed cross-domain domain drop, subtract target mAP from the same checkpoint’s source-domain test mAP (percentage points if mAP is scaled to 0–100). Do not compare against a separately selected target-trained checkpoint.',
              '', '## Capture provenance limitation', '',
              f"Dataset 1 has {capture['dataset1']['proxy_groups']} filename-prefix groups, of which {capture['dataset1']['mixed_split_proxy_groups']} span multiple splits. The prefix is an unverified proxy, not a confirmed video ID. Datasets 1 and 2 contain extracted video frames; verified video/tree/physical bunch IDs are not available in the M6 manifest. Dataset 3 uses generated filenames. M5 removes known leakage, but this does not prove capture-level independence.",
              '', 'Preserve the predeclared eligible test sets. In-domain scores and domain-drop estimates may be optimistic/confounded by correlated frames; do not describe them as capture-disjoint results. A provenance-based group-held-out sensitivity analysis is recommended if metadata is obtained; it is not part of this primary image-split protocol.',
              '', 'Sources: [Dataset 1 paper](https://doi.org/10.1038/s41597-023-01958-x), [Dataset 2 paper](https://doi.org/10.1038/s41597-025-05227-x).', '',
              '## Reproduce', '', '```bash', 'python -m scripts.preprocessing.prepare_benchmark_experiments', '```', '',
              'Local fit views: `data/processed/benchmark_experiments/<training_id>/{yolo,coco}/`. YOLO YAML contains a machine-local absolute path and is generated on each machine. Hardlinks are used when supported; treat linked image and label files as read-only. Use `--copy` on a fresh run for independent copies. No generated image/label files are tracked.', '',
              '- [Protocol JSON](../configs/experiments/benchmark_protocol.json)', '- [Evaluation matrix](../results/experiments/evaluation_matrix.csv)', '- [Setup summary](../results/experiments/experiment_setup_summary.json)', '- [Capture audit](../results/experiments/capture_provenance_audit.json)', '',
              'M7 authorizes M8 evaluation setup. Model-specific loader/prediction smoke tests and training configurations remain M9 tasks.', '']
    return '\n'.join(lines)


def update_readme(text):
    marker = '## Fixed Experimental Protocol'
    if marker not in text:
        require('## Evaluation Metrics' in text, 'README metrics heading missing.')
        text = text.replace('## Evaluation Metrics', marker+'\n\nSix source-only training configurations and twelve test evaluation cases per architecture are defined in [Experimental Protocol](docs/experimental_protocol.md). The image-level splits are preserved; capture-level independence is not established. Use the explicit evaluation matrix for held-out testing.\n\n## Evaluation Metrics',1)
    text = text.replace('| M7 | Experimental Split and LODO Setup | Pending |','| M7 | Experimental Split and LODO Setup | Completed |')
    text = text.replace('- [ ] Final experimental dataset preparation.','- [x] Final experimental dataset preparation.')
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--copy', action='store_true', help='Use independent copies instead of hardlinks; requires extra disk space.')
    args = parser.parse_args()
    require(not DEST.exists(), f'Experiment views already exist: {DEST}; refusing overwrite.')
    input_hashes = {rel(p): lf_sha(p) for p in (M6,MANIFEST)}
    m6, grouped, coco_data = load_inputs()
    capture = capture_audit(grouped)
    fits, evaluations = build_plan(grouped)
    protocol = {'stage':'M7', 'protocol_version':'1.0', 'models':MODELS, 'class_mapping':m6['class_mapping'],
                'split_policy':'preserve_M5_image_splits', 'fit_test_isolation':'source train/valid only; explicit test matrix',
                'checkpoint_selection':'source validation mAP50-95', 'default_seed':42,
                'model_variants_and_training_budget':'to be pinned in M9', 'training_configurations':fits, 'evaluations':evaluations,
                'capture_group_independence_established':False}
    readme_before = README.read_bytes()
    readme = update_readme(README.read_text(encoding='utf-8'))
    for p in (PROTOCOL,SUMMARY,DOC): p.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='m7_',dir=PROCESSED) as temp, TemporaryDirectory(prefix='m7_reports_',dir=ROOT) as rt:
        stage = Path(temp)/DEST.name; stage.mkdir(); t = Path(rt)
        methods = build_views(stage,fits,grouped,coco_data,args.copy)
        (t/PROTOCOL.name).write_bytes(json_bytes(protocol))
        (t/CAPTURE.name).write_bytes(json_bytes(capture))
        with (t/MATRIX.name).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(evaluations[0]),lineterminator='\n'); w.writeheader(); w.writerows(evaluations)
        (t/DOC.name).write_bytes(document(fits,evaluations,capture).encode('utf-8'))
        summary = {'stage':'M7','status':'EXPERIMENTS_PREPARED_AND_VERIFIED','input_artifact_lf_sha256':input_hashes,
                   'unique_benchmark_totals':m6['totals'],'training_configurations_per_architecture':len(fits),
                   'evaluation_cases_per_architecture':len(evaluations),'evaluation_type_counts':dict(Counter(e['evaluation_type'] for e in evaluations)),
                   'training_runs_three_models_one_seed':len(fits)*len(MODELS),'evaluation_runs_three_models_one_seed':len(evaluations)*len(MODELS),
                   'source_only_train_valid':True,'test_in_training_views':False,'fit_test_exact_hash_overlap':0,
                   'capture_group_independence_established':False,'dataset1_mixed_filename_proxy_groups':capture['dataset1']['mixed_split_proxy_groups'],
                   'model_loader_smoke_test_completed':False,'source_dataset_modified':False,'approved_for_evaluation_pipeline':True,
                   'approved_for_final_benchmark_training':False,
                   'output_artifact_sha256':{rel(p):sha(t/p.name) for p in (PROTOCOL,CAPTURE,MATRIX,DOC)}}
        (t/SUMMARY.name).write_bytes(json_bytes(summary)); (t/README.name).write_bytes(readme.encode('utf-8'))
        for p in (M6,MANIFEST): require(lf_sha(p)==input_hashes[rel(p)], f'Input changed during setup: {p}')
        require(README.read_bytes()==readme_before and not DEST.exists(),'Concurrent output/input change.')
        publications=[(t/p.name,p) for p in (PROTOCOL,CAPTURE,MATRIX,DOC,SUMMARY)]
        for src,dst in publications:
            if dst.exists(): require(src.read_text(encoding='utf-8')==dst.read_text(encoding='utf-8'),f'Existing tracked artifact differs: {dst}')
        created=[]
        try:
            stage.rename(DEST); created.append(DEST)
            for src,dst in publications:
                if not dst.exists(): src.rename(dst); created.append(dst)
            if readme!=readme_before.decode('utf-8').replace('\r\n','\n'): os.replace(t/README.name,README)
        except Exception:
            for p in reversed(created):
                if p.is_dir(): shutil.rmtree(p)
                else: p.unlink()
            raise
    print('\nM7 EXPERIMENT SETUP SUMMARY')
    print(f'Training configurations per model: {len(fits)}')
    print(f'Evaluation cases per model: {len(evaluations)}')
    print('Fit-test exact hash overlap: 0')
    print('Test in fitting views: False')
    print('LODO target in fitting views: False')
    print(f"Dataset1 mixed filename proxy groups: {capture['dataset1']['mixed_split_proxy_groups']} (unverified provenance)")
    print(f'Local materialization: {methods}')
    print('Status: EXPERIMENTS_PREPARED_AND_VERIFIED')
    print('M8 evaluation pipeline: APPROVED')
    print(f'Experiment views: {rel(DEST)}')
    print(f'Protocol: {rel(PROTOCOL)}')
    print(f'Report: {rel(SUMMARY)}')
    return 0


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except (OSError,ValueError,KeyError,TypeError,yaml.YAMLError) as exc:
        print(f'[ERROR] {exc}')
        raise SystemExit(1)
