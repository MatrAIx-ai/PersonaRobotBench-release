"""Exact-source HEAVY253/293 auxiliary controls using the retained qualified native mechanics.

This reuses code/assets only. It never reattributes old214/294 control traces or
admits an amplitude score without fresh exact-source native control evidence.
"""
import argparse
import json
from pathlib import Path
import signal

import components_sign_humanoid_run as native
from bind_sign_source_contracts import IMMUTABLE_FIELDS
from components_runtime import resolve_runtime
from components_sign_run import request_stop, sha, write_json
from sign_history_amplitude import validate_candidate
from sign_history_amplitude_qualification import pin_qualified_native

ROOT = Path(__file__).resolve().parents[1]
ORIGINS = {253: (214, 'v2', 'history_amplitude_repeated_lowering'),
           293: (294, 'v1', 'history_amplitude_wide_lowering')}
_prepare, _verify = native.prepare, native.verify


def prepare(args, out, runtime, root=ROOT):
    root = Path(root)
    origin, version, negative = ORIGINS[args.number]
    contract = json.loads(args.contract.read_text())
    criterion = validate_candidate(contract, root, verify_sources=True)
    if criterion['clip_id'] != args.number or args.mode not in ('positive', 'no_action', negative):
        raise ValueError('Wrong exact-source development control binding')
    original_path = root / f'configs/tasks/persona_candidates/autsl_heavy_humanoid_v1_clip{origin}_history_amplitude_{version}_qualified.json'
    original = json.loads(original_path.read_text())
    if any(contract.get(key) != original.get(key) for key in IMMUTABLE_FIELDS):
        raise ValueError('Reused native mechanics require identical immutable task fields')
    job, manifest = _prepare(args, out, runtime, root)
    pin = pin_qualified_native(original, root, job, Path(manifest['external_hand_asset']['path']),
                               Path(manifest['robot_body_asset']['path']), runtime)
    for name, digest in pin['modules'].items():
        manifest['frozen_source_hashes']['scripts/' + name] = digest
    provenance = [original_path, root / pin['qualification']['path']]
    provenance += [Path(pin['source_job']) / 'scripts' / name for name in pin['modules']]
    # Reuse the retained prospective authored actions explicitly. The original
    # native factory intentionally admits only214/294; changing a target source
    # ID to unlock it would corrupt provenance. The new wrapper registers this
    # recipe while retaining the fresh target contract for all checks/metadata.
    qualification = json.loads((root / pin['qualification']['path']).read_text())
    original_control = next(row for row in qualification['controls'] if row['role'] == 'wrong_style')
    control_folder = Path(original_control['output'])
    plan_path = control_folder.parent / 'controls_plan.json'
    events_path = control_folder / 'episode/autonomous_events.json'
    plan = json.loads(plan_path.read_text())
    planned = next(row for row in plan['controls'] if row['mode'] == negative)['authored_actions']
    if planned != [event['action'] for event in json.loads(events_path.read_text())]:
        raise ValueError('Original authored-control plan differs from its retained action execution')
    recipe = dict(schema='heavy_development_authored_control_recipe.v1', target_clip=args.number, origin_clip=origin,
                  target_source_condition=contract['source_condition'], mode=negative, authored_actions=planned,
                  origin_plan=dict(path=str(plan_path), sha256=sha(plan_path)),
                  scope='Authored auxiliary action sequence only, not source motion or reattributed old control evidence.')
    write_json(job / 'history_control_recipe.json', recipe)
    manifest['frozen_source_hashes']['history_control_recipe.json'] = sha(job / 'history_control_recipe.json')
    old = str(job / 'scripts/components_sign_humanoid.py')
    if manifest['driver_command'].count(old) != 1:
        raise ValueError('Unexpected native control command')
    manifest['driver_command'] = [str(job / 'scripts/components_sign_history_development.py') if token == old else token
                                  for token in manifest['driver_command']]
    provenance += [plan_path, events_path]
    manifest['reused_control_runtime'] = dict(origin_clip=origin, target_clip=args.number, pin=pin,
        scope='Reuse of task-identical native code/assets only; new exact-source control and history qualification remain pending.',
        provenance=[dict(path=str(path.resolve()), sha256=sha(path)) for path in provenance])
    manifest['source_persona_success'] = 'NOT_EVALUATED_PENDING_EXACT_SOURCE_CONTROLS'
    write_json(job / 'prepared.json', manifest)
    write_json(out / 'protocol.json', manifest)
    return job, manifest


def verify(job, manifest):
    result = _verify(job, manifest)
    changed = []
    for record in manifest['reused_control_runtime']['provenance']:
        try:
            intact = sha(record['path']) == record['sha256']
        except OSError:
            intact = False
        if not intact:
            changed.append(record['path'])
    result['reused_native_provenance'] = dict(intact=not changed, changed_or_missing_paths=changed)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--number', type=int, choices=ORIGINS, required=True)
    parser.add_argument('--mode', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--instruction-mode', choices=['described'], default='described')
    parser.add_argument('--hand-asset', type=Path)
    parser.add_argument('--g1-asset', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    native.prepare, native.verify = prepare, verify
    if args.prepare_only:
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=False)
        job, manifest = prepare(args, out, resolve_runtime(ROOT))
        integrity = verify(job, manifest)
        write_json(out / 'cpu_preparation.json', dict(status='PREPARED_NOT_EXECUTED', new_model_calls=0, input_integrity=integrity))
        return 0 if all(row['intact'] for row in integrity.values()) else 1
    return native.execute(args)


if __name__ == '__main__':
    raise SystemExit(main())
