"""Explicit scope inventory and sequential native Isaac threshold review."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from threshold_review import ROOT, OUT, build_catalog

INCLUDED = {'hand_gesture', 'headphone_position', 'joint_position',
            'object_placement', 'stable_grasp', 'board_clearing', 'jar_opening'}


def build_queue():
    catalog, _ = build_catalog()
    routes_path=ROOT/'motion_player/threshold_review/review_routes.json'
    routes=json.loads(routes_path.read_text(encoding='utf-8')).get('routes',{}) if routes_path.exists() else {}
    coverage_path=OUT/'scene_coverage_audit/report.json'
    coverage=json.loads(coverage_path.read_text(encoding='utf-8')) if coverage_path.exists() else {}
    coverage_rows={r['number']:r for r in coverage.get('rows',[])} if coverage.get('criteria_commit')==catalog['criteria_commit'] else {}
    rows = []
    for row in catalog['samples']:
        eligible = row['checker'] in INCLUDED
        report_path = ROOT / 'outputs/isaac_full_audit' / f'{row["number"]:03d}' / 'verification.json'
        audit = json.loads(report_path.read_text()) if report_path.exists() else {}
        route=routes.get(str(row['number']),{})
        scene=ROOT/route['scene']/'scene.json' if route else ROOT/'motion_player/interaction'/f'{row["number"]:03d}'/'scene.json'
        candidates=[ROOT/base/f'{row["number"]:03d}'/'verification.json' for base in
                    ('outputs/interaction_review','outputs/remote_interaction/interaction_review')]
        existing=[p for p in candidates if p.exists()]
        if route:
            routed_report=ROOT/route['output_root']/route['tag']/'verification.json'
            existing=[routed_report] if routed_report.exists() else []
        scene_usd=scene.parent/'initial.usda'
        scene_hash=hashlib.sha256(scene_usd.read_bytes()).hexdigest() if scene_usd.exists() else None
        matching=[p for p in existing if json.loads(p.read_text()).get('scene_sha256')==scene_hash]
        physical_report=max(matching or existing,key=lambda p:p.stat().st_mtime) if existing else None
        physical=json.loads(physical_report.read_text()) if physical_report else {}
        stale=bool(physical and physical.get('scene_sha256')!=scene_hash)
        model_review=coverage_rows.get(row['number'],{})
        model_scene=model_review.get('scene') or {}
        coverage_stale=bool(model_review and model_scene.get('scene_sha256')!=scene_hash)
        route_valid=bool(route and not stale and physical and scene_hash==route.get('scene_sha256'))
        rows.append({k: row[k] for k in ('number', 'key', 'action', 'task_group', 'checker', 'isaac_available')} |
                    {'eligible': eligible, 'numeric_fields': len(row['fields']),
                     'native_audit': audit.get('isaac_replay', 'NOT_VERIFIED'),
                     'physical_scene_available':scene.exists(),
                     'physical_validation':'STALE_SCENE' if stale else physical.get('physics_validation','NOT_VERIFIED'),
                     'physical_report':str(physical_report) if physical_report else None,
                     'physical_runtime':physical.get('runtime'),
                     'initial_scene_ready':None if stale else physical.get('initial_state_ready',physical.get('initial_scene_ready')),
                     'adapted_task_outcome':'STALE_SCENE' if stale else physical.get('task_outcome',physical.get('task_score',{}).get('outcome','NOT_EVALUATED')),
                     'scene_coverage_status':route.get('assessment') if route_valid else 'STALE_COVERAGE' if coverage_stale else model_review.get('assessment','NOT_AUDITED'),
                     'scene_coverage_findings':route.get('findings',[]) if route_valid else [] if coverage_stale else model_review.get('findings',[]),
                     'review_route':route if route_valid else None,
                     'review_route_configured':bool(route),
                     'condition_version':route.get('condition_version') if route_valid else None,
                     'object_state_outcome':route.get('object_state_outcome') if route_valid else None,
                     'legacy_outcome':route.get('legacy_outcome') if route_valid else None,
                     'task_outcome': 'NOT_EVALUABLE',
                     'reason': ('Authored physical scene; original source replay remains separate' if scene.exists() else 'Body gesture; finger measurements still missing' if eligible and row['checker']=='hand_gesture' else 'Coarse task; motion resources or task signals missing' if eligible else
                                'Excluded: precision interaction, material/food/liquid state or detailed support layout')})
    playable = [r for r in rows if r['eligible'] and (r['isaac_available'] or r.get('review_route'))]
    missing = [r for r in rows if r['eligible'] and not (r['isaac_available'] or r.get('review_route'))]
    payload = {'criteria_commit': catalog['criteria_commit'],
               'scope': 'Include coarse grasp/place/open/clear, headphones and gestures; exclude precise/material/liquid interactions.',
               'counts': {'criteria': len(rows), 'eligible': len(playable)+len(missing),
                          'playable': len(playable), 'missing': len(missing), 'excluded': sum(not r['eligible'] for r in rows)},
               'playable_numbers': [r['number'] for r in playable], 'samples': rows}
    (OUT / 'isaac_review_queue.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = [payload['scope'], json.dumps(payload['counts']), '', 'PLAYABLE: ' + ', '.join(str(r['number']) for r in playable), '']
    for title, subset in [('PLAYABLE', playable), ('MISSING REPLAY', missing), ('EXCLUDED', [r for r in rows if not r['eligible']])]:
        lines.append(title)
        lines.extend(f"{r['number']:03d} | {r['key']} | {r['task_group']} | {r['numeric_fields']} numeric fields | model: {r['scene_coverage_status']} | {r['reason']}" for r in subset)
        lines.append('')
    (OUT / 'isaac_review_numbers.txt').write_text('\n'.join(lines), encoding='utf-8')
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--queue', action='store_true')
    parser.add_argument('--number', type=int)
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--interaction', action='store_true',help='Only the 18 authored object scenes')
    parser.add_argument('--motion-only', action='store_true',help='Use original kinematic replay even when a physical scene exists')
    parser.add_argument('--manual',action='store_true',help='Human-operated physical joint sliders for object scenes')
    parser.add_argument('--isaac-python', default=os.environ.get('ROBOBENCH_ISAAC_PYTHON') or
                        (r'D:\Isaac\env\python.exe' if os.name == 'nt' else sys.executable),
                        help='Python executable in an Isaac Sim environment')
    args = parser.parse_args()
    data = build_queue()
    numbers = data['playable_numbers']
    physical=[r['number'] for r in data['samples'] if r['number'] in numbers and
              (r['physical_scene_available'] or r.get('review_route_configured'))]
    if args.interaction:
        numbers=physical
    print(json.dumps(data['counts']), flush=True)
    print(' '.join(map(str, numbers)), flush=True)
    if args.list:
        return
    if args.number is not None:
        if args.number not in numbers:
            raise SystemExit('Not in the available coarse-motion review queue; see isaac_review_numbers.txt')
        numbers = numbers[numbers.index(args.number):] if args.queue else [args.number]
    elif not args.queue:
        numbers = numbers[:1]
    env = os.environ.copy()
    env.update(PYTHONPATH='', PYTHONUTF8='1', ACCEPT_EULA='Y')
    if os.name == 'nt':
        isaac_dir=Path(args.isaac_python).resolve().parent
        env['PATH'] = os.pathsep.join(str(p) for p in
                                    [isaac_dir, isaac_dir/'Library/bin', isaac_dir/'Scripts']) + os.pathsep + env.get('PATH', '')
    for n in numbers:
        item=next(r for r in data['samples'] if r['number']==n)
        print('SCENE COVERAGE:',item['scene_coverage_status'],flush=True)
        for finding in item['scene_coverage_findings']:print('  '+finding,flush=True)
        if item.get('condition_version'):
            print('RECORDED REVIEW:',item['condition_version'],'object:',item['object_state_outcome'],'legacy:',item['legacy_outcome'],flush=True)
        use_physics=n in physical and not args.motion_only
        if args.motion_only and not item['isaac_available']:
            raise SystemExit(f'{n}: source motion is not installed; use the default authored recorded reference or provide your authorized local bundle.')
        if use_physics and item.get('review_route_configured') and not item.get('review_route'):
            raise SystemExit(f'{n}: selected repair scene/evidence is missing or its SHA256 changed; refusing to fall back to an older scene.')
        route=item.get('review_route') if use_physics and not args.manual else None
        if args.manual and use_physics and item.get('review_route') and not (ROOT/item['review_route']['scene']/'motion.npz').exists():
            raise SystemExit(f'{n}: this source-based manual mode requires local licensed motion. Default recorded contact review is available without it.')
        if route:
            command=[args.isaac_python,str(ROOT/'scripts/review_contact_trace.py'),'--kind',route['kind'],'--tag',route['tag'],'--output-root',route['output_root']]
            result=subprocess.run(command,cwd=ROOT,env=env)
            report=ROOT/route['output_root']/route['tag']/'review_session.json'
            state=json.loads(report.read_text()) if report.exists() else {}
            if result.returncode or not state.get('review_next'):break
            continue
        command=[args.isaac_python, str(ROOT/'scripts/run_interaction_review.py' if use_physics else ROOT/'scripts/motion_player.py'), '--number', str(n)]
        if not use_physics:command.extend(['--threshold-overlay','--loops','1000','--graphics-api','dx12' if os.name == 'nt' else 'vulkan'])
        if not use_physics and args.motion_only:command.append('--without-task-model')
        elif args.manual:
            command.append('--manual')
            if item.get('review_route'):command.extend(['--scene',item['review_route']['scene']])
        result = subprocess.run(command, cwd=ROOT, env=env)
        report = ROOT / ('outputs/interaction_review' if use_physics else 'outputs/numbered_motion_replay') / (f'{n:03d}'+('_manual' if use_physics and args.manual else '')) / 'verification.json'
        state = json.loads(report.read_text()) if report.exists() else {}
        if result.returncode or not state.get('review_next'):
            break


if __name__ == '__main__':
    main()
