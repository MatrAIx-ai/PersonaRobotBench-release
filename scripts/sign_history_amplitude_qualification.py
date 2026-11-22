"""Admit a new opt-in history criterion only from source gates and native controls.

Qualification is scoped to one unchanged source/task/embodiment, not inherited
by another clip. Original neutral-normalized persona rules remain pending.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from sign_history_amplitude_calibration import admission

NATIVE_MODULES = ('components_sign_humanoid.py', 'components_sign_humanoid_scene.py',
                  'components_sign_humanoid_kinematics.py', 'components_sign_humanoid_metrics.py')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_admission(criterion, root):
    studies = [read(Path(root) / record['path']) for record in criterion['calibration']['studies']]
    cases = [next(case for case in study['cases'] if case['clip_id'] == criterion['clip_id']) for study in studies]
    return admission(cases, [rule['feature'] for rule in criterion['constraints']], criterion['calibration']['gates'])


def control_evidence(contract, run, role, root):
    from sign_history_amplitude import score_candidate
    run = Path(run).resolve()
    protocol, execution = read(run / 'protocol.json'), read(run / 'execution.json')
    verification = read(run / 'episode/verification.json')
    frozen = run / 'job/configs/tasks' / Path(protocol['contract_source_path']).name
    original = read(frozen)
    task_contract = lambda value: {k: v for k, v in value.items() if k != 'source_persona_candidate'}
    if (sha(frozen) != protocol['contract_sha256'] or task_contract(original) != task_contract(contract)
            or verification.get('contract_sha256') != protocol['contract_sha256']
            or verification.get('parameters', {}).get('mode') != protocol['mode']
            or verification['source_condition'] != contract['source_condition']):
        raise ValueError('Native qualification source/task contract mismatch')
    groups = execution.get('input_integrity', {})
    if (protocol['mode'] == 'astra' or protocol['model'] is not None or protocol['max_model_requests'] != 0
            or execution['model_requested'] is not False or execution.get('broker_exit') is not None
            or execution.get('driver_exit') not in (0, 1) or not groups
            or not all(group['intact'] for group in groups.values()) or execution.get('cleanup_errors')
            or list((run / 'spool').glob('*/requests/*.json'))):
        raise ValueError('Native qualification requires intact auxiliary controls without model calls')
    score = score_candidate(contract, run / 'episode')
    task = verification['task_outcome']
    if role == 'positive':
        admitted = task == 'PASS' and score['candidate_success'] is True
    elif role == 'wrong_style':
        admitted = task == 'PASS' and score['candidate_success'] is False
    elif role == 'no_action':
        insufficient = score['status'] == 'NOT_EVALUATED' and score.get('reason') == 'ValueError: Insufficient post-initialization measured frames'
        admitted = protocol['mode'] == 'no_action' and task in ('FAIL', 'NOT_EVALUABLE') and (score['candidate_success'] is False or insufficient)
    else:
        raise ValueError('Unknown native qualification role')
    files = ['protocol.json', 'execution.json', 'episode/verification.json', 'episode/trace.json', 'episode/scene.json']
    native = dict(modules={}, assets={}, runtime=protocol['runtime'])
    for name in NATIVE_MODULES:
        expected = protocol['frozen_source_hashes']['scripts/' + name]
        if sha(run / 'job/scripts' / name) != expected:
            raise ValueError('Qualified native implementation changed after the control')
        native['modules'][name] = expected
    for name in ('external_hand_asset', 'robot_body_asset'):
        asset = protocol[name]
        if sha(asset['path']) != asset['entrypoint_sha256'] or any(
                sha(Path(asset['directory']) / key) != expected for key, expected in asset['directory_file_hashes'].items()):
            raise ValueError('Qualified native embodiment assets changed')
        native['assets'][name] = {key: asset[key] for key in ('entrypoint_sha256', 'directory_file_hashes')}
    return dict(role=role, mode=protocol['mode'], output=str(run), admitted=admitted, task_outcome=task,
        candidate=score, actual_control_contract_sha256=sha(frozen),
        native_implementation=native, files={name: sha(run / name) for name in files})


def evaluate(contract, controls, root):
    criterion = contract['source_persona_candidate']['criterion']
    source = source_admission(criterion, root)
    rows = [control_evidence(contract, path, role, root) for role, path in controls.items()]
    if rows and any(row['native_implementation'] != rows[0]['native_implementation'] for row in rows):
        raise ValueError('Qualification controls used different native implementations or assets')
    eligible = (source['eligible'] and set(controls) == {'positive', 'no_action', 'wrong_style'}
                and all(row['admitted'] for row in rows))
    return dict(schema='sign_history_amplitude_native_qualification.v1', status='ELIGIBLE' if eligible else 'NOT_QUALIFIED',
        criterion_sha256=contract['source_persona_candidate']['criterion_sha256'],
        source_condition=contract['source_condition'], source_admission=source, controls=rows,
        native_implementation=rows[0]['native_implementation'] if rows else None,
        native_source_job=str(Path(controls['positive']).resolve() / 'job') if 'positive' in controls else None,
        scope='New whole-recording observed-history amplitude consistency, on this source/task only. Auxiliary control qualification is not a model trial or complete sign recognition.',
        original_persona_status='PENDING_SOURCE_PERSONA_ADAPTER', original_rules_replaced=0,
        native_controls_are_auxiliary=True, new_model_calls=0,
        measurement_code_sha256={name: sha(Path(root) / name) for name in
            ('scripts/sign_history_amplitude.py', 'scripts/sign_history_amplitude_calibration.py',
             'scripts/sign_history_amplitude_qualification.py', 'scripts/v2d_robot_motion_features.py',
             'scripts/v2d_source_motion_features.py')})


def validate_qualification(contract, root):
    option = contract['source_persona_candidate']
    reference = option.get('qualification')
    if reference is None:
        if option.get('primary_score_opt_in'):
            raise ValueError('Primary amplitude score requires native qualification evidence')
        return None
    root = Path(root).resolve()
    path = (root / reference['path']).resolve()
    if not path.is_relative_to(root) or sha(path) != reference['sha256'] or option.get('primary_score_opt_in') is not True:
        raise ValueError('Invalid opt-in amplitude qualification binding')
    report = read(path)
    if (report['status'] != 'ELIGIBLE' or report['criterion_sha256'] != option['criterion_sha256']
            or report['source_condition'] != contract['source_condition']):
        raise ValueError('Amplitude qualification is not eligible for this criterion/source')
    if option.get('robot_geometry_context') != robot_geometry_context(report):
        raise ValueError('Actor geometry context differs from measured qualified control')
    for name, expected in report['measurement_code_sha256'].items():
        if sha(root / name) != expected:
            raise ValueError('Amplitude qualification measurement code changed')
    for row in report['controls']:
        for name, expected in row['files'].items():
            if sha(Path(row['output']) / name) != expected:
                raise ValueError('Amplitude qualification native evidence changed')
    controls = {row['role']: row['output'] for row in report['controls']}
    current = evaluate(contract, controls, root)
    if current != report:
        raise ValueError('Amplitude qualification no longer matches native measured controls')
    return report


def robot_geometry_context(report):
    positive = next(row for row in report['controls'] if row['role'] == 'positive')
    return dict(shoulder_width_m=positive['candidate']['measurement']['shoulder_width_m'],
        provenance='Measured positive native control shoulder width; not a human attribute. Each scored episode uses its own measured width.',
        control_trace_sha256=positive['files']['episode/trace.json'])


def pin_qualified_native(contract, root, job, hand, g1, runtime):
    """Qualified-only preparation uses exactly the control-qualified native code."""
    import shutil
    report = validate_qualification(contract, root)
    if report is None:
        return None
    expected = report['native_implementation']
    if runtime.record() != expected['runtime']:
        raise ValueError('Selected native runtime differs from qualified control runtime')
    for key, path in (('external_hand_asset', Path(hand)), ('robot_body_asset', Path(g1))):
        inventory = {str(file.relative_to(path.parent)): sha(file) for file in sorted(path.parent.rglob('*')) if file.is_file()}
        if dict(entrypoint_sha256=sha(path), directory_file_hashes=inventory) != expected['assets'][key]:
            raise ValueError('Selected model embodiment differs from qualified control assets')
    source_job = Path(report['native_source_job'])
    for name, digest in expected['modules'].items():
        source = source_job / 'scripts' / name
        if sha(source) != digest:
            raise ValueError('Pinned native control module changed')
        shutil.copy2(source, Path(job) / 'scripts' / name)
    return dict(scope='Exact control-qualified native implementation; current launcher/profile/scorer remain separately frozen.',
        source_job=str(source_job), modules=expected['modules'], qualification=contract['source_persona_candidate']['qualification'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contract', type=Path, required=True)
    for role in ('positive', 'no-action', 'wrong-style'):
        parser.add_argument('--' + role, type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--qualified-contract', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    contract = read(args.contract)
    from sign_history_amplitude import validate_candidate
    validate_candidate(contract, root, verify_sources=True)
    result = evaluate(contract, dict(positive=args.positive, no_action=args.no_action, wrong_style=args.wrong_style), root)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False);stream.write('\n')
    if args.qualified_contract is not None:
        if result['status'] != 'ELIGIBLE':
            raise ValueError('Cannot create primary opt-in contract from failed controls/source gates')
        qualified = copy.deepcopy(contract)
        qualified['source_persona_candidate'].update(primary_score_opt_in=True,
            qualification=dict(path=str(args.out.resolve().relative_to(root)), sha256=sha(args.out)),
            robot_geometry_context=robot_geometry_context(result))
        with args.qualified_contract.open('x') as stream:
            json.dump(qualified, stream, indent=2, allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status=result['status'], source_eligible=result['source_admission']['eligible'],
        controls=[dict(role=row['role'], task=row['task_outcome'], candidate=row['candidate']['status']) for row in result['controls']])))


if __name__ == '__main__':
    main()
