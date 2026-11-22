"""Bind the explicit SISTER201 Astra route to measured development controls."""
import hashlib
import json
from pathlib import Path
import shutil

from sign_sister201 import SOURCE, validate_contract

QUALIFICATION_SHA256 = '19f29e9ae7912a54255c27f7ea35df49eed3f588eec575159bbc53e1387a2176'
CONTROL_CONTRACT_SHA256 = '368ac48d3f12449814947009909f5d2389f7df94da16db896b9e61017b585ad4'
MODULES = ('components_sign_humanoid.py', 'components_sign_humanoid_scene.py',
           'components_sign_humanoid_kinematics.py', 'components_sign_humanoid_metrics.py',
           'components_sign_sister201.py', 'sign_sister201.py', 'sign_tree211.py')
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
    if (option.get('id') != 'sister201_source_manual_v1' or not path.is_relative_to(root)
            or reference.get('sha256') != QUALIFICATION_SHA256 or sha(path) != QUALIFICATION_SHA256
            or option.get('control_contract_sha256') != CONTROL_CONTRACT_SHA256):
        raise ValueError('Unqualified SISTER201 adapter reference')
    report = read(path)
    for record in [contract['source_video'], *contract['evidence_bindings']]:
        source = Path(record['path'])
        source = source if source.is_absolute() else root / source
        if sha(source) != record['sha256']:
            raise ValueError('SISTER201 source/calibration evidence changed')
    if report.get('status') != 'QUALIFIED_SCOPED_DEVELOPMENT_CONTROLS' or len(report.get('results', [])) != 3:
        raise ValueError('SISTER201 controls are not qualified')
    expected = {'positive': 'PASS', 'no_action': 'FAIL', 'wrong_action': 'FAIL'}
    if {row['mode']: row['expected_outcome'] for row in report['results']} != expected:
        raise ValueError('SISTER201 qualification control set changed')
    protocols = []
    for row in report['results']:
        folder = Path(row['native_directory'])
        for name in ('protocol.json', 'execution.json', 'episode/verification.json', 'episode/autonomous_events.json'):
            if sha(folder / name) != row['metadata_sha256'][name]:
                raise ValueError('SISTER201 qualified runtime/execution metadata changed')
        if (not row['pass_all'] or not all(row['checks'].values())
                or sha(folder.parent / 'frozen_plan.json') != report['frozen_plan_sha256']):
            raise ValueError('SISTER201 qualification proof changed')
        for relative, key in (('episode/trace.json', 'raw_trace_sha256'), ('episode/scene.json', 'saved_scene_sha256'),
                              ('episode/measurements.json', 'saved_measurements_sha256')):
            if sha(folder / relative) != row[key]:
                raise ValueError('SISTER201 measured control evidence changed')
        protocol, execution = read(folder / 'protocol.json'), read(folder / 'execution.json')
        verification = read(folder / 'episode/verification.json')
        original = folder / 'job/configs/tasks/autsl_sister_humanoid_clip201_manual_v1.json'
        if sha(original) != CONTROL_CONTRACT_SHA256 or protocol['contract_sha256'] != CONTROL_CONTRACT_SHA256:
            raise ValueError('SISTER201 control criterion changed')
        core = lambda value: {key: item for key, item in value.items() if key not in BRIDGE_METADATA}
        original_value = read(original)
        if core(contract) != core(original_value):
            raise ValueError('SISTER201 source/manual criterion differs from qualified controls')
        if (any(contract['evaluation_scope'].get(key) != value
                for key, value in original_value['evaluation_scope'].items())
                or contract['evaluation_scope'].get('independent_holdout') is not False
                or contract.get('source_persona_evaluation') != 'N/A'):
            raise ValueError('SISTER201 development/manual/persona scope changed')
        if (verification['scoring'] != row['score'] or verification['source_condition'] != SOURCE
                or verification['task_outcome'] != expected[row['mode']] or verification['physics_validation'] != 'PASS_SCOPED'
                or execution.get('driver_exit') != 0 or execution.get('cleanup_errors')
                or execution.get('model_requested') is not False or execution.get('broker_exit') is not None
                or not all(item['intact'] for item in execution['input_integrity'].values())
                or protocol['max_model_requests'] != 0 or protocol['broker_command'] is not None):
            raise ValueError('SISTER201 native control outcome/provenance changed')
        plan = read(folder.parent / 'frozen_plan.json')
        for name, digest in protocol['frozen_source_hashes'].items():
            if sha(folder / 'job' / name) != digest:
                raise ValueError('SISTER201 frozen control inputs changed')
            if name.startswith('scripts/') and plan['input_hashes'].get(name) != digest:
                raise ValueError('SISTER201 matched producer differs from prospective plan')
        protocols.append(protocol)
    signature = lambda protocol: ({name: protocol['frozen_source_hashes']['scripts/' + name] for name in MODULES},
                                  protocol['runtime'],
                                  [{key: protocol[label][key] for key in ('entrypoint_sha256', 'directory_file_hashes')}
                                   for label in ('external_hand_asset', 'robot_body_asset')])
    if any(signature(protocol) != signature(protocols[0]) for protocol in protocols[1:]):
        raise ValueError('SISTER201 controls use different native implementations')
    return report


def pin_native(contract, root, job, hand, g1, runtime):
    report = validate_qualification(contract, root)
    positive = next(row for row in report['results'] if row['mode'] == 'positive')
    folder = Path(positive['native_directory'])
    protocol = read(folder / 'protocol.json')
    if runtime.record() != protocol['runtime']:
        raise ValueError('SISTER201 selected runtime differs from qualified controls')
    for label, entry in (('external_hand_asset', Path(hand)), ('robot_body_asset', Path(g1))):
        expected = protocol[label]
        actual = {str(path.relative_to(entry.parent)): sha(path) for path in sorted(entry.parent.rglob('*')) if path.is_file()}
        if sha(entry) != expected['entrypoint_sha256'] or actual != expected['directory_file_hashes']:
            raise ValueError('SISTER201 selected assets differ from qualified controls')
    modules = {name: protocol['frozen_source_hashes']['scripts/' + name] for name in MODULES}
    for name, digest in modules.items():
        source = folder / 'job/scripts' / name
        if sha(source) != digest:
            raise ValueError('SISTER201 qualified producer changed')
        shutil.copy2(source, job / 'scripts' / name)
    return dict(adapter='sister201_source_manual_v1', modules=modules, source_job=str(folder / 'job'),
                qualification=contract['native_adapter']['qualification'],
                scope='Exact control-qualified native physics/measurement modules; separate trusted Astra launcher/public observations.')
