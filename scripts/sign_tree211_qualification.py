"""Bind the explicit TREE211 Astra route to measured development controls."""
import hashlib
import json
from pathlib import Path
import shutil

from sign_tree211 import SOURCE, validate_contract

QUALIFICATION_SHA256 = 'd86b405ecb0487886f50a704caccc78453497454c71c3fdfc79abba60966e814'
CONTROL_CONTRACT_SHA256 = 'c9e09396d07b1aa22a832bb99f73722430e2a741dd31f603c877cb600702a810'
MODULES = ('components_sign_humanoid.py', 'components_sign_humanoid_scene.py',
           'components_sign_humanoid_kinematics.py', 'components_sign_humanoid_metrics.py',
           'components_sign_tree211.py', 'sign_tree211.py')
BRIDGE_METADATA = {'native_adapter', 'execution_contract', 'evaluation_scope',
                   'source_persona_applicability', 'source_persona_evaluation'}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_qualification(contract, root):
    root = Path(root).resolve()
    validate_contract(contract)
    option = contract.get('native_adapter', {})
    reference = option.get('qualification', {})
    path = (root / reference.get('path', '')).resolve()
    if (option.get('id') != 'tree211_source_manual_v1' or not path.is_relative_to(root)
            or reference.get('sha256') != QUALIFICATION_SHA256 or sha(path) != QUALIFICATION_SHA256
            or option.get('control_contract_sha256') != CONTROL_CONTRACT_SHA256):
        raise ValueError('Unqualified TREE211 adapter reference')
    report = read(path)
    for record in [contract['source_video'], *contract['evidence_bindings']]:
        source = Path(record['path'])
        source = source if source.is_absolute() else root / source
        if sha(source) != record['sha256']:
            raise ValueError('TREE211 source/calibration evidence changed')
    if report.get('status') != 'QUALIFIED_SCOPED_DEVELOPMENT_CONTROLS' or len(report.get('results', [])) != 3:
        raise ValueError('TREE211 controls are not qualified')
    expected = {'positive': 'PASS', 'no_action': 'FAIL', 'wrong_handshape_s': 'FAIL'}
    if {row['mode']: row['expected_outcome'] for row in report['results']} != expected:
        raise ValueError('TREE211 qualification control set changed')
    protocols = []
    for row in report['results']:
        folder = Path(row['native_directory'])
        for name in ('protocol.json', 'execution.json', 'episode/verification.json', 'episode/autonomous_events.json'):
            if sha(folder / name) != row['metadata_sha256'][name]:
                raise ValueError('TREE211 qualified runtime/execution metadata changed')
        if (not row['pass_all'] or not all(row['checks'].values())
                or sha(folder.parent / 'frozen_plan.json') != report['frozen_plan_sha256']):
            raise ValueError('TREE211 qualification proof changed')
        for relative, key in (('episode/trace.json', 'raw_trace_sha256'), ('episode/scene.json', 'saved_scene_sha256'),
                              ('episode/measurements.json', 'saved_measurements_sha256')):
            if sha(folder / relative) != row[key]:
                raise ValueError('TREE211 measured control evidence changed')
        protocol, execution = read(folder / 'protocol.json'), read(folder / 'execution.json')
        verification = read(folder / 'episode/verification.json')
        original = folder / 'job/configs/tasks/autsl_tree_humanoid_clip211_manual_v1.json'
        if sha(original) != CONTROL_CONTRACT_SHA256 or protocol['contract_sha256'] != CONTROL_CONTRACT_SHA256:
            raise ValueError('TREE211 control criterion changed')
        core = lambda value: {key: item for key, item in value.items() if key not in BRIDGE_METADATA}
        original_value = read(original)
        if core(contract) != core(original_value):
            raise ValueError('TREE211 source/manual criterion differs from qualified controls')
        if (any(contract['evaluation_scope'].get(key) != value
                for key, value in original_value['evaluation_scope'].items())
                or contract['evaluation_scope'].get('independent_holdout') is not False
                or contract.get('source_persona_evaluation') != 'N/A'):
            raise ValueError('TREE211 development/manual/persona scope changed')
        if (verification['scoring'] != row['score'] or verification['source_condition'] != SOURCE
                or verification['task_outcome'] != expected[row['mode']] or verification['physics_validation'] != 'PASS_SCOPED'
                or execution.get('driver_exit') != 0 or execution.get('cleanup_errors')
                or execution.get('model_requested') is not False or execution.get('broker_exit') is not None
                or not all(item['intact'] for item in execution['input_integrity'].values())
                or protocol['max_model_requests'] != 0 or protocol['broker_command'] is not None):
            raise ValueError('TREE211 native control outcome/provenance changed')
        plan = read(folder.parent / 'frozen_plan.json')
        for name, digest in protocol['frozen_source_hashes'].items():
            if sha(folder / 'job' / name) != digest:
                raise ValueError('TREE211 frozen control inputs changed')
            if name.startswith('scripts/') and plan['input_hashes'].get(name) != digest:
                raise ValueError('TREE211 matched producer differs from prospective plan')
        protocols.append(protocol)
    signature = lambda protocol: ({name: protocol['frozen_source_hashes']['scripts/' + name] for name in MODULES},
                                  protocol['runtime'],
                                  [{key: protocol[label][key] for key in ('entrypoint_sha256', 'directory_file_hashes')}
                                   for label in ('external_hand_asset', 'robot_body_asset')])
    if any(signature(protocol) != signature(protocols[0]) for protocol in protocols[1:]):
        raise ValueError('TREE211 controls use different native implementations')
    return report


def pin_native(contract, root, job, hand, g1, runtime):
    report = validate_qualification(contract, root)
    positive = next(row for row in report['results'] if row['mode'] == 'positive')
    folder = Path(positive['native_directory'])
    protocol = read(folder / 'protocol.json')
    if runtime.record() != protocol['runtime']:
        raise ValueError('TREE211 selected runtime differs from qualified controls')
    for label, entry in (('external_hand_asset', Path(hand)), ('robot_body_asset', Path(g1))):
        expected = protocol[label]
        actual = {str(path.relative_to(entry.parent)): sha(path) for path in sorted(entry.parent.rglob('*')) if path.is_file()}
        if sha(entry) != expected['entrypoint_sha256'] or actual != expected['directory_file_hashes']:
            raise ValueError('TREE211 selected assets differ from qualified controls')
    modules = {name: protocol['frozen_source_hashes']['scripts/' + name] for name in MODULES}
    for name, digest in modules.items():
        source = folder / 'job/scripts' / name
        if sha(source) != digest:
            raise ValueError('TREE211 qualified producer changed')
        shutil.copy2(source, job / 'scripts' / name)
    return dict(adapter='tree211_source_manual_v1', modules=modules, source_job=str(folder / 'job'),
                qualification=contract['native_adapter']['qualification'],
                scope='Exact control-qualified native physics/measurement modules; separate trusted Astra launcher/public observations.')
