"""Stage passing authored references without redistributing NTU source motion.

No Git mutation. Recorded execution and frozen tested implementations retain
their exact bytes; JSON traces are compressed losslessly.
"""
import argparse
import ast
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    root, out = a.root.resolve(), a.output.resolve()
    assert not out.exists(), 'Use a new staging directory; do not overwrite a release'
    out.mkdir(parents=True)
    routes = read(root/'motion_player/threshold_review/review_routes.json')['routes']
    reviews = read(root/'motion_player/threshold_review/object_state_review/report.json')
    repairs = read(root/'motion_player/threshold_review/success_repairs/report.json')
    repair_rows = {r['number']: r for r in repairs['rows']}
    passed = {r['number'] for r in reviews['rows'] if r['outcome'] == 'PASS'}
    assert len(passed) == 17 and 154 not in passed
    publication = {'schema_version': 1, 'scope': 'Passing authored scripted-contact references, not source retarget or persona-policy success',
                   'published_numbers': sorted(passed), 'unfinished_numbers': [154],
                   'withheld_source_motion_dataset': 'ntu120', 'rows': []}

    def copy(source, target, compress=False):
        target.parent.mkdir(parents=True, exist_ok=True)
        if compress:
            with Path(source).open('rb') as src, gzip.open(str(target)+'.gz', 'wb', compresslevel=6) as dst:
                shutil.copyfileobj(src, dst)
        else:
            shutil.copyfile(source, target)

    selected_routes = {}
    for number in sorted(passed):
        rt = dict(routes[str(number)])
        scene = root/rt['scene']
        for source in scene.iterdir():
            if source.is_file() and not (number >= 600 and source.name == 'motion.npz'):
                copy(source, out/rt['scene']/source.name)
        source_evidence = root/rt['output_root']
        tags = [rt['tag']]
        negative = (repair_rows.get(number) or {}).get('negative_tag')
        if number in (177, 197):
            negative = f'{number}_fixture_full_no_action_v12'
        if number == 119:
            negative = 'compact_negative_closed'
        if negative:
            tags.append(negative)
        destination_root = rt['scene']+'/evidence'
        for tag in tags:
            folder = source_evidence/tag
            assert (folder/'verification.json').is_file(), tag
            for source in folder.rglob('*'):
                if not source.is_file():
                    continue
                rel = source.relative_to(folder)
                if any(x.startswith('review_overrides') for x in rel.parts):
                    continue
                if source.name in {'review_session.json', 'scene_tested.usda', 'preview.gif'}:
                    continue
                if source.suffix in {'.log', '.mp4'}:
                    continue
                if source.name.endswith('.json.gz') and source.with_suffix('').exists():
                    continue
                target = out/destination_root/tag/rel
                copy(source, target, compress=source.name in {'trace.json', 'measurements.json', 'scorer_input.json', 'thread.json'})
        rt['output_root'] = destination_root
        selected_routes[str(number)] = rt
        publication['rows'].append({'number': number, 'scene': rt['scene'], 'tag': rt['tag'],
                                    'negative_tag': negative, 'kind': rt['kind'],
                                    'output_root': destination_root,
                                    'original_source_motion_included': number < 600,
                                    'scope': 'Authored robot control and measured object state; source demonstration remains separate'})
    paths = ['motion_player/index.json', 'motion_player/success_criteria.json',
             'motion_player/threshold_review/object_state_review/report.json',
             'motion_player/threshold_review/success_repairs/report.json']
    for path in paths:
        copy(root/path, out/path)
    route_path = out/'motion_player/threshold_review/review_routes.json'
    route_path.write_text(json.dumps({'schema_version': 1, 'routes': selected_routes}, indent=2), encoding='utf-8')
    pub_path = out/'motion_player/interaction/release_index.json'
    pub_path.write_text(json.dumps(publication, indent=2), encoding='utf-8')
    seeds = ['isaac_review_queue', 'review_contact_trace', 'run_interaction_review', 'threshold_review',
             'motion_player', 'local_motion_replay', 'standalone_motion_reader',
             'experiment_contact_transfer', 'experiment_open_jar', 'audit_contact_transfer',
             'audit_headphone_contact', 'object_state_conditions', 'recheck700_inventory',
             'recheck700_native_worker', 'recheck700_contact_sheets', 'package_ready_v2d']
    done = set()
    while seeds:
        name = seeds.pop()
        source = root/'scripts'/f'{name}.py'
        if name in done or not source.exists():
            continue
        done.add(name)
        text = source.read_text(encoding='utf-8-sig')
        destination = out/'scripts'/source.name
        destination.parent.mkdir(exist_ok=True)
        destination.write_text(text.replace('\r\n', '\n'), encoding='utf-8')
        for node in ast.walk(ast.parse(text)):
            imports = [x.name.split('.')[0] for x in node.names] if isinstance(node, ast.Import) else [node.module.split('.')[0]] if isinstance(node, ast.ImportFrom) and node.module else []
            seeds.extend(x for x in imports if (root/'scripts'/f'{x}.py').exists())
    # Publish audit facts and non-NTU evidence; no licensed source retarget arrays or captures.
    audit = root/'outputs/recheck700_20261015'
    public = out/'reports/v2d_recheck_20261015'
    public.mkdir(parents=True)
    report = read(audit/'report.json')
    for row in report['samples']:
        row['published_authored_scene'] = row['number'] in passed
        if row['dataset'] == 'ntu120':
            captures = row['native_replay'].pop('captures', [])
            row['native_replay']['captures_count_verified_locally'] = len(captures)
            row['native_replay']['source_retarget_evidence_withheld'] = True
    report['publication'] = {'published_authored_scenes': 17, 'original_body_motion_packages_already_published': 190,
                             'ntu_source_retargets_retained_locally': 59,
                             'note': '249 is the local CS01 replay count, not the number of source motions redistributed by this release.'}
    (public/'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    for name in ['priority_lists.json', 'final_integrity.json', 'visual_review.json', 'gpu_environment.csv']:
        copy(audit/name, public/name)
    notice = ('This is a local CS01 resource audit. This release publishes 17 passing authored scenes. '
              'Clip 154 remains unfinished. NTU source-derived trajectories and body-replay screenshots are withheld; '
              'only independently scripted contact references are packaged.\n\n')
    (public/'report.md').write_text(notice+(audit/'report.md').read_text(encoding='utf-8'), encoding='utf-8')
    page = (audit/'report.html').read_text(encoding='utf-8')
    start = page.index('const data=')+len('const data=')
    end = page.index(';function render', start)
    payload = json.dumps(report['samples'], ensure_ascii=False).replace('<', '\\u003c')
    page = page[:start]+payload+page[end:]
    page = page.replace('<h1>', '<p>'+notice+'</p><h1>', 1)
    (public/'report.html').write_text(page, encoding='utf-8')
    for row in report['samples']:
        if row['dataset'] == 'ntu120':
            continue
        folder = audit/'native'/f"{row['number']:03d}"
        if folder.exists():
            for image in folder.glob('frame_*.png'):
                copy(image, public/'native'/folder.name/image.name)
    # Explicitly reject accidentally bundled source NTU trajectories.
    assert not any((out/'motion_player/interaction').glob('6*/motion.npz'))
    for f in out.rglob('*'):
        if f.is_file():
            assert f.stat().st_size < 100_000_000, f'GitHub file-size limit: {f}'
    archive = out.parent/(out.name+'.tar.gz')
    with tarfile.open(archive, 'w:gz', compresslevel=3) as tar:
        for f in sorted(out.rglob('*')):
            if f.is_file():
                tar.add(f, arcname=f.relative_to(out).as_posix(), recursive=False)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(archive.suffix+'.sha256').write_text(digest+'\n')
    print(json.dumps({'archive': str(archive), 'bytes': archive.stat().st_size,
                      'sha256': digest, 'published_authored_numbers': sorted(passed), 'runtime_modules': sorted(done)}, indent=2))


if __name__ == '__main__':
    main()
