"""Join fresh per-clip source/media, native RTX and object-scene evidence.

Missing original media are not replaced by rendered robot movies. No success
thresholds or playback mappings are changed. Run on CS01, not the desktop GPU.
"""
import argparse
from collections import Counter
import datetime
import hashlib
import html
import json
from pathlib import Path
import subprocess


def read(path, default=None):
    return json.loads(Path(path).read_text(encoding='utf-8-sig')) if Path(path).exists() else default


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


GESTURES = {'flick hair', 'hush (quite)', 'make ok sign', 'make victory sign',
            'snapping fingers', 'thumb down', 'thumb up'}


def interaction(row):
    if row['dataset'] in {'gait3d', 'autsl', 'wlasl'}:
        return False, 'Walking or sign-language execution; a signed object name does not imply a physical prop.'
    if row['dataset'] in {'actionsense', 'arctic', 'epic_kitchens'}:
        return True, 'Dataset action annotation requires a manipulated object, appliance or material state.'
    if row['dataset'] == 'ntu120':
        return row['action'] not in GESTURES, 'NTU action annotation; gesture/hair actions separated from prop tasks.'
    return None, 'Unknown dataset; manual semantic review required.'


def required_models(row):
    action = row['action'].lower()
    if not interaction(row)[0]:
        return []
    if row['dataset'] == 'arctic':
        return [action.split(' ', 1)[1]+' with relevant articulated state and hand contact']
    if 'headphone' in action:
        return ['headphones', 'head-relative fit / removal state']
    if 'jar' in action:
        return ['jar body', 'lid', 'opening / thread engagement state']
    if 'dishwasher' in action:
        return ['dishwasher body/door/racks', '3 each large plates, small plates, bowls, mugs, glasses, utensil sets', 'source/destination occupancy']
    if any(x in action for x in ['cucumber', 'potato', 'bread', 'spread']):
        objects = [x for x in ['cucumber', 'potato', 'bread', 'almond butter', 'jelly'] if x in action]
        if 'peel' in action:
            return objects+['peeler', 'peel/material removal state']
        if 'slice' in action:
            return objects+['knife', 'cutting board', 'cut/separation state']
        return objects+['spreading utensil', 'spread coverage/material state']
    if 'clear cutting board' in action:
        return ['cutting board', 'removable items/residue', 'cleared-area state']
    if 'pour water' in action:
        return ['pitcher', 'glass', 'liquid amount/transfer state']
    if action.startswith('clean '):
        return [x for x in ['pan', 'plate', 'sponge', 'towel'] if x in action]+['surface cleanliness / dirt state']
    if '3 each' in action:
        return ['specified plate/bowl/mug/glass/utensil inventory', 'table/cabinet support and placement slots']
    if row['dataset'] == 'actionsense':
        return ['manipulated supplies', 'relevant refrigerator/cabinet/drawer', 'door/drawer and item-placement state']
    if row['dataset'] == 'epic_kitchens':
        return [x for x in ['cupboard', 'fridge', 'drawer', 'tap', 'plate'] if x in action]+(['towel / drying state'] if 'dry hand' in action else ['relevant opening/flow/placement state'])
    ntu = {'bounce ball': ['ball', 'floor contact'], 'counting money': ['banknotes', 'count/separation state'],
           'cutting nails': ['nail clippers', 'finger/nail proxy', 'cut state'],
           'cutting paper (using scissors)': ['scissors', 'paper', 'cut/separation state'],
           'juggling table tennis balls': ['table tennis balls', 'flight/contact state'],
           'shoot at the basket': ['ball', 'basket/hoop', 'ball-through-hoop state'],
           'staple book': ['stapler', 'book/paper', 'staple state'],
           'tennis bat swing': ['tennis bat/racket', 'grasp state; ball/impact if required by the task contract']}
    return ntu.get(action, ['Manual task-object requirement review needed'])


def inspect_scene(folder):
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics
    spec = read(folder/'scene.json')
    usd = folder/'initial.usda'
    result = {'scene_json': str(folder/'scene.json'), 'initial_usd': str(usd),
              'scene_sha256': sha(usd), 'task_group': spec.get('task_group'),
              'assumptions': spec.get('assumptions', []),
              'appliance': spec.get('appliance'), 'objects': [], 'errors': []}
    stage = Usd.Stage.Open(str(usd))
    assert stage, 'USD failed to open'
    result['composition_errors'] = [str(e) for e in stage.GetCompositionErrors()]
    for name, obj in spec.get('objects', {}).items():
        prim = stage.GetPrimAtPath(obj['path'])
        children = list(Usd.PrimRange(prim)) if prim else []
        geometries = [p for p in children if p.IsA(UsdGeom.Gprim)]
        colliders = [p for p in children if p.HasAPI(UsdPhysics.CollisionAPI)]
        r = dict(name=name, class_id=obj.get('class_id'), path=obj['path'],
                 prim_exists=bool(prim), render_geometry_count=len(geometries),
                 collider_count=len(colliders), rigid_body=bool(prim and prim.HasAPI(UsdPhysics.RigidBodyAPI)))
        result['objects'].append(r)
        if not prim or not geometries:
            result['errors'].append('Missing object/render geometry: '+name)
    result['object_count'] = len(result['objects'])
    result['all_objects_have_rigid_body_and_colliders'] = bool(result['objects']) and all(
        o['rigid_body'] and o['collider_count'] > 0 for o in result['objects'])
    result['non_robot_joints'] = [str(p.GetPath()) for p in stage.Traverse()
                                  if p.IsA(UsdPhysics.Joint) and not str(p.GetPath()).startswith('/World/Robot/')]
    result['status'] = ('MODEL_INVALID' if result['errors'] or result['composition_errors']
                        else 'AUTHORED_SIMPLIFIED_MODEL_PRESENT' if result['objects'] else 'NO_TASK_OBJECTS')
    result['original_scene_reconstruction_verified'] = False
    return result


def decode(path, ffmpeg, cache):
    key = str(path.resolve())
    identity = [path.stat().st_size, path.stat().st_mtime_ns]
    if key in cache and cache[key].get('identity') == identity:
        return cache[key]
    try:
        p = subprocess.run([str(ffmpeg), '-nostdin', '-v', 'error', '-xerror', '-i', key,
                            '-map', '0:v:0', '-an', '-f', 'null', '-'],
                           capture_output=True, text=True, timeout=180)
        r = {'status': 'PASS_FULL_DECODE' if p.returncode == 0 else 'FAIL_DECODE',
             'identity': identity, 'path': key, 'sha256': sha(path),
             'error': p.stderr[-2000:] if p.returncode else None}
    except Exception as e:
        r = {'status': 'FAIL_DECODE', 'identity': identity, 'path': key, 'error': repr(e)}
    cache[key] = r
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--audit-root', type=Path, required=True)
    p.add_argument('--decode-media', action='store_true')
    p.add_argument('--require-native-complete', action='store_true')
    a = p.parse_args()
    root = a.root.resolve()
    out = a.audit_root.resolve()
    inputs = out/'input'
    index = read(inputs/'motion_player/index.json')
    assert len(index['samples']) == 700 and [r['number'] for r in index['samples']] == list(range(1, 701))
    traces = {r['number']: r for r in read(inputs/'motion_player/source_trace.json')['samples']}
    local = read(out/'local_source_inventory.json')
    local_rows = {r['number']: r for r in local['samples']}
    routes = read(root/'motion_player/threshold_review/review_routes.json', {}).get('routes', {})
    criteria = read(inputs/'motion_player/success_criteria.json')['samples']
    cache = read(out/'media_decode_cache.json', {})
    ffmpeg = out/'bin/ffmpeg'
    scenes = {}
    authored_variants = {}
    for path in (root/'motion_player/interaction').glob('*/scene.json'):
        spec = read(path)
        authored_variants.setdefault(spec['number'], []).append(str(path.parent.relative_to(root)))
    rows = []
    for sample in index['samples']:
        n = sample['number']
        row = {k: sample[k] for k in ('number', 'key', 'dataset', 'action')}
        row['has_criteria'] = sample['key'] in criteria
        row['interaction_required'], row['interaction_basis'] = interaction(sample)
        row['required_models_from_annotation'] = required_models(sample)
        source = local_rows[n]
        assert source['key'] == sample['key'], 'Source inventory identity mismatch'
        remote_files = [root/rel for rel in source['declared_paths'] if (root/rel).is_file()]
        videos = [f for f in remote_files if f.suffix.lower() in {'.avi', '.mp4', '.mov', '.mkv', '.webm'}]
        source_video_declared = any(Path(f).suffix.lower() in {'.avi', '.mp4', '.mov', '.mkv', '.webm'}
                                    for f in source['declared_paths'])
        row['source_media'] = {'declared_paths': source['declared_paths'],
                               'local_existing_files': source['existing_files'],
                               'remote_existing_files': [str(f) for f in remote_files],
                               'historical_acquisition_status': traces.get(n, {}).get('status'),
                               'status': 'PRESENT_NEEDS_DECODE' if videos else
                               'MISSING_AT_CHECKED_PATHS' if source_video_declared else
                               'NO_STANDALONE_VIDEO_DECLARED'}
        if videos and a.decode_media:
            row['source_media']['decodes'] = [decode(f, ffmpeg, cache) for f in videos]
            row['source_media']['status'] = ('PASS_FULL_DECODE' if any(r['status'] == 'PASS_FULL_DECODE'
                                                   for r in row['source_media']['decodes']) else 'FAIL_DECODE')
        # Recovered full session for 154 is related raw evidence, not the numbered cropped clip.
        if n == 154:
            source_full = root/'outputs/154_real_to_sim_source/PG1_2022-06-14-13-52-03.avi'
            if source_full.exists():
                row['source_media']['related_full_session_video'] = str(source_full)
                row['source_media']['related_video_is_numbered_clip'] = False
                if a.decode_media:
                    row['source_media']['related_full_session_decode'] = decode(source_full, ffmpeg, cache)
        mapping = sample.get('playback')
        fresh = read(out/'native'/f'{n:03d}'/'verification.json', {})
        if fresh:
            assert fresh['number'] == n and fresh['key'] == sample['key'], 'Native report identity mismatch'
        row['native_replay'] = fresh or {'status': 'PENDING_NATIVE_RECHECK' if mapping and mapping.get('kind') != 'video'
                                         else 'VIDEO_ONLY_NOT_NATIVE' if mapping else 'MISSING_MOTION_RESOURCES'}
        if not mapping:
            row['native_replay']['historical_resource_reason'] = traces.get(n, {}).get('reason')
            row['native_replay']['historical_resource_status'] = traces.get(n, {}).get('status')
        row['cached_robot_video'] = {'status': 'NOT_INCLUDED'}
        if mapping:
            base = inputs/'motion_player/bundles'/mapping['bundle']
            if not base.exists():
                base = inputs/'work/persona-branch-review-20261005/examples/real_human'/mapping['bundle']
            meta = read(base/mapping['metadata'], {})
            if 'samples' in meta:
                item = next((x for x in meta['samples'] if x['key'] == sample['key']), {})
                meta = read(base/item.get('metadata', '__missing__'), {})
            video = base/(meta.get('video') or 'media/replay.mp4')
            if video.is_file():
                row['cached_robot_video'] = (decode(video, ffmpeg, cache) if a.decode_media else
                                              {'status': 'PRESENT_NEEDS_DECODE', 'path': str(video)})
                row['cached_robot_video']['is_original_human_video'] = False
        route = routes.get(str(n), {})
        scene = root/route['scene'] if route else root/'motion_player/interaction'/f'{n:03d}'
        if (scene/'scene.json').is_file() and (scene/'initial.usda').is_file():
            assert read(scene/'scene.json')['number'] == n, 'Scene identity mismatch'
            key = str(scene)
            if key not in scenes:
                try:
                    scenes[key] = inspect_scene(scene)
                except Exception as e:
                    scenes[key] = {'status': 'MODEL_INVALID', 'error': repr(e), 'scene_json': str(scene/'scene.json')}
            row['object_model'] = scenes[key]
            row['object_model']['selected_reference_outcome'] = route.get('object_state_outcome')
            row['object_model']['scope'] = ('Separately authored scene, not object trajectories in source robot-only replay. '
                                           'Model presence does not prove original-action completeness or physics success.')
        else:
            row['object_model'] = {'status': 'MISSING_TASK_OBJECT_MODEL' if row['interaction_required'] else
                                  'NOT_REQUIRED_BY_ACTION' if row['interaction_required'] is False else 'NEEDS_SEMANTIC_REVIEW'}
        rows.append(row)
    assert len({r['key'] for r in rows}) == 700
    if a.require_native_complete:
        assert not any(r['native_replay']['status'] == 'PENDING_NATIVE_RECHECK' for r in rows), 'Native recheck is still running'
    lists = {
        'native_replay_pass': [r['number'] for r in rows if r['native_replay']['status'] == 'PASS_ISAAC_RENDER'],
        'native_replay_unavailable': [r['number'] for r in rows if r['native_replay']['status'] in {'MISSING_MOTION_RESOURCES', 'VIDEO_ONLY_NOT_NATIVE'}],
        'native_replay_fail': [r['number'] for r in rows if r['native_replay']['status'] == 'FAIL'],
        'video_only': [r['number'] for r in rows if r['native_replay']['status'] == 'VIDEO_ONLY_NOT_NATIVE'],
        'authored_object_models': [r['number'] for r in rows if r['object_model']['status'] == 'AUTHORED_SIMPLIFIED_MODEL_PRESENT'],
        'missing_task_object_models': [r['number'] for r in rows if r['object_model']['status'] == 'MISSING_TASK_OBJECT_MODEL'],
        'replayable_but_missing_task_objects': [r['number'] for r in rows if r['native_replay']['status'] == 'PASS_ISAAC_RENDER' and r['object_model']['status'] == 'MISSING_TASK_OBJECT_MODEL'],
    }
    def counts(subset):
        return {'samples': len(subset), 'source_media': dict(Counter(r['source_media']['status'] for r in subset)),
                'cached_robot_video': dict(Counter(r['cached_robot_video']['status'] for r in subset)),
                'native_replay': dict(Counter(r['native_replay']['status'] for r in subset)),
                'interaction_required': sum(r['interaction_required'] is True for r in subset),
                'object_model': dict(Counter(r['object_model']['status'] for r in subset))}
    report = {'checked_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'index_sha256': sha(inputs/'motion_player/index.json'),
              'native_worker_sha256': sha(out/'native_worker.py'),
              'inventory_script_sha256': sha(Path(__file__)),
              'scope': '700 frozen numbered clips; fresh CS01 RTX checks where native motion exists; declared source paths on specified local roots and CS01; authored model composition checks.',
              'limitations': ['Original human videos are distinct from cached rendered robot videos.',
                             'No claim about uninspected private servers or inaccessible original dataset archives.',
                             'Interaction requirement follows annotations, not visual review of missing source media.',
                             'Three rendered frames and pose readbacks, all source timestamps advanced; kinematic replay only.',
                             'Native replay does not establish finger fidelity, semantic action correctness, contact or dynamics.',
                             'Simplified authored object models do not establish source-faithful reconstruction or personalized success.'],
              'checked_local_roots': local['checked_roots'], 'checked_remote_root': str(root),
              'all_authored_scene_numbers': sorted(authored_variants),
              'authored_variant_count': sum(len(v) for v in authored_variants.values()),
              'authored_variants_by_number': authored_variants,
              'number_lists': lists,
              'counts': counts(rows),
              'datasets': {d: counts([r for r in rows if r['dataset'] == d]) for d in sorted({r['dataset'] for r in rows})},
              'samples': rows}
    (out/'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    (out/'priority_lists.json').write_text(json.dumps(lists, indent=2), encoding='utf-8')
    (out/'media_decode_cache.json').write_text(json.dumps(cache, indent=2), encoding='utf-8')
    lines = ['# 700-clip availability recheck', '', report['checked_utc'], '',
             '| Dataset | Clips | Fresh Isaac PASS | Missing native motion | Interaction clips | Authored object models |',
             '|---|---:|---:|---:|---:|---:|']
    for d, c in report['datasets'].items():
        lines.append(f"| {d} | {c['samples']} | {c['native_replay'].get('PASS_ISAAC_RENDER', 0)} | {c['native_replay'].get('MISSING_MOTION_RESOURCES', 0)} | {c['interaction_required']} | {c['object_model'].get('AUTHORED_SIMPLIFIED_MODEL_PRESENT', 0)} |")
    lines += ['', '## Limits', ''] + ['- '+s for s in report['limitations']]
    lines += ['', '## Per-clip results', '', '| ID | Dataset | Action | Human source media | Cached robot video | Native Isaac | Task object model | Required objects / state |', '|---|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append('| '+' | '.join(str(v).replace('|', '\\|') for v in
                     [r['number'], r['dataset'], r['action'], r['source_media']['status'],
                      r['cached_robot_video']['status'], r['native_replay']['status'], r['object_model']['status'],
                      '; '.join(r['required_models_from_annotation'])])+' |')
    (out/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    payload = json.dumps(rows, ensure_ascii=False).replace('<', '\\u003c')
    page = '''<!doctype html><meta charset="utf-8"><title>700 条逐条复查</title>
<style>body{font:14px system-ui;margin:24px}table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}th{background:#eee;position:sticky;top:0}input{padding:8px;width:40%}pre{white-space:pre-wrap}</style>
<h1>700 条逐条复查</h1><p>编号来自 motion_player/index.json 的固定 1–700 编号，与 persona 任务编号不同。原始人类视频、机器人渲染视频、原生 Isaac 回放、任务物体模型分别核查。能回放不等于物体交互成功。展开每条详情可查看实际截图、源文件路径和所需模型。</p><pre>__COUNTS__</pre>
<input id="filter" placeholder="#107 for exact ID; action, dataset or status"><span id="count"></span><table><thead><tr><th>ID</th><th>Dataset / action</th><th>Human source</th><th>Robot video</th><th>Native Isaac</th><th>Object model / details</th></tr></thead><tbody id="rows"></tbody></table>
<script>const data=__DATA__;function render(){const q=document.getElementById('filter').value.toLowerCase(),body=document.getElementById('rows');body.replaceChildren();let n=0;for(const r of data){if(q&&(q.startsWith('#')?String(r.number)!==q.slice(1):!JSON.stringify(r).toLowerCase().includes(q)))continue;n++;const tr=document.createElement('tr');for(const v of [r.number,r.dataset+' / '+r.action,r.source_media.status,r.cached_robot_video.status,r.native_replay.status,r.object_model.status]){const td=document.createElement('td');td.textContent=v;tr.append(td);}const details=document.createElement('details'),summary=document.createElement('summary'),pre=document.createElement('pre');summary.textContent='Evidence and required models';pre.textContent=JSON.stringify(r,null,2);details.append(summary);for(const c of r.native_replay.captures||[]){const link=document.createElement('a'),img=document.createElement('img');link.href='native/'+String(r.number).padStart(3,'0')+'/'+c.path;img.src=link.href;img.width=160;img.loading='lazy';link.append(img);details.append(link);}details.append(pre);tr.lastChild.append(details);body.append(tr);}document.getElementById('count').textContent=' '+n+' clips';}document.getElementById('filter').oninput=render;render();</script>'''
    (out/'report.html').write_text(page.replace('__DATA__', payload).replace(
        '__COUNTS__', html.escape(json.dumps(report['counts'], indent=2, ensure_ascii=False))), encoding='utf-8')
    print(json.dumps(report['counts'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
