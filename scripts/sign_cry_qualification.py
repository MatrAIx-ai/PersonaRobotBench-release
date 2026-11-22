"""Exact CRY255 controls and explicit task-mechanics equivalence for four siblings.

Anchor traces always belong to clip255. Equivalence admits a new measured trial;
it never supplies target success or a source-persona score.
"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from bind_sign_source_contracts import IMMUTABLE_FIELDS
from sign_cry_equivalence_probe import MODULES

ADAPTER = 'cry_native_task_equivalence_v1'
TARGETS = (235, 236, 255, 275, 295)
QUALIFICATION_PATH = 'reports/v2d_sign_development_20261113/cry255_native_qualification.json'
# Assigned only after all nine measured controls and raw recomputations pass.
QUALIFICATION_SHA256 = '3b29e793a7358194ee658ee66ba6dc74dc4dd504f05c1e6a19abf77a22dfba36'
BASE_SHA256 = {235: 'fb1480e91c41a79275c2db7d1ff81b63043fe0e4dd7ab9303800465484efe098', 236: '95f22633af654d7928531f3d257dcaa871ede2507ee41364c3d9867ed09d46ab', 255: '40a1a36b3a40df9f7055d9e3eaa7331675f1ba15b8d3da2f14db269e7314212d', 275: '0a611d5ed34582a56b3d50dab9780ce7be62509ff21e63c4cb80bcc6bee17aa4', 295: '8fa53d68ec6563adf9dcc04e421611e7a614f0c4890123702280c7a579b8faea'}
SOURCE_RECORD_SHA256 = {235: 'c4d5adae8c99d7c7d063e61c94627feddab3b2150bc5efac840ca18cb155a6e7', 236: 'c9eebe09b3aed55099ea718d727827ba7ecd341e391413618ded9d47161993ee', 255: '1ec6aa0f4468bcf617ff03c45a19829ebdb8a528003e41c9557c48e2bf7a8a65', 275: '3e72ed48d8aca3bd92ab0f0fb4f0b96170462186745a8cb45002f61e23440c7e', 295: '9dea788823f73d547671f8ee39b1ce8d90025dd94e2e4a67d2f9cdadc2962b75'}
ANCHOR_SOURCE = dict(dataset='autsl', sample_id='signer3_sample346', user_id='signer3', semantic_action='cry', variation_id=None)
ROLES = dict(positive='PASS', positive_two_fingers='PASS', no_action='FAIL', touch_only='FAIL',
             stroke_without_contact='FAIL', upward_stroke='FAIL', sideways_stroke='FAIL',
             wrong_start='FAIL', wrong_handshape_5='FAIL')
ALLOWED_SOURCE_DIFFERENCES = {'source_condition', 'source_persona_applicability', 'calibration', 'user_history',
                            'evaluation_scope', 'source_persona_evaluation', 'source_persona_status'}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def base_path(root, number):
    return Path(root) / f'configs/tasks/development/autsl_cry_humanoid_v1_clip{number}.json'


def task_equal(anchor, target):
    if any((key in anchor) != (key in target) or anchor.get(key) != target.get(key) for key in IMMUTABLE_FIELDS):
        raise ValueError('CRY immutable task fields differ; fresh physical controls required')
    differences = {key for key in anchor.keys() | target.keys() if anchor.get(key) != target.get(key)}
    if differences - ALLOWED_SOURCE_DIFFERENCES:
        raise ValueError('CRY differences exceed exact source/history/exposure metadata')


def assets(protocol):
    return {label: {key: protocol[label][key] for key in ('entrypoint_sha256', 'directory_file_hashes')}
            for label in ('external_hand_asset', 'robot_body_asset')}


def collect_anchor(run):
    """Read retained raw audits, binding every underlying measured input again."""
    run = Path(run).resolve()
    state, plan = read(run / 'dispatcher_status.json'), read(run / 'frozen_plan.json')
    if (state.get('status') != 'NINE_CONTROLS_RAW_RECHECKED_PENDING_QUALIFICATION_REPORT'
            or len(state.get('results', [])) != 9 or {r['mode'] for r in state['results']} != set(ROLES)
            or any(row['error'] is not None for row in state['results']) or plan['expected_task'] != ROLES
            or len(plan['modes']) != 9 or set(plan['modes']) != set(ROLES)
            or state['plan_sha256'] != sha(run / 'frozen_plan.json')):
        raise ValueError('All nine CRY255 native controls and independent raw audits are required')
    rows, signature = [], None
    source_root = Path(plan['source_root'])
    for relative, digest in plan['input_hashes'].items():
        if sha(source_root / relative) != digest:
            raise ValueError('Prospective CRY plan source changed: ' + relative)
    source_review = read(source_root / 'reports/v2d_sign_development_20261113/cry255_source_review.json')
    for record in source_review['inputs'].values():
        source = Path(record['path'])
        source = source if source.is_absolute() else source_root / source
        if sha(source) != record['sha256']:
            raise ValueError('CRY reviewed source/semantic evidence changed')
    for role in ROLES:
        native = run / role
        if next(row['native_directory'] for row in state['results'] if row['mode'] == role) != str(native):
            raise ValueError('CRY dispatcher output path changed')
        audit_path = run / 'raw_recheck' / role / 'audit.json'
        audit = read(audit_path)
        protocol, execution = read(native / 'protocol.json'), read(native / 'execution.json')
        verification = read(native / 'episode/verification.json')
        frozen_contract = native / 'job/configs/tasks' / Path(protocol['contract_source_path']).name
        original = read(frozen_contract)
        if (audit['status'] != 'RAW_RECHECK_PASS' or not audit['checks'] or not all(audit['checks'].values())
                or audit['mode'] != role or audit['clip_id'] != 255 or audit['native_directory'] != str(native)
                or audit['source_condition'] != ANCHOR_SOURCE or audit['primary_persona_success'] is not None
                or audit['new_model_calls'] != 0 or audit['new_simulations_by_auditor'] != 0
                or audit['task_score'] != verification['scoring'] or audit['task_score']['outcome'] != ROLES[role]
                or audit['task_score'].get('physical_checks_pass') is not True
                or original['source_condition'] != ANCHOR_SOURCE or original['controls_required'] != ROLES
                or sha(frozen_contract) != BASE_SHA256[255] or protocol['contract_sha256'] != BASE_SHA256[255]
                or protocol['mode'] != role or protocol['clip_id'] != 255 or protocol['runtime'] != plan['runtime']
                or protocol['max_model_requests'] != 0 or protocol['broker_command'] is not None
                or execution['model_requested'] is not False or execution['driver_exit'] != 0 or execution['cleanup_errors']
                or verification.get('primary_persona_success') is not None):
            raise ValueError('CRY raw audit does not prove the exact required control: ' + role)
        for relative, digest in audit['metadata_sha256'].items():
            if sha(native / relative) != digest:
                raise ValueError('CRY measured artifact changed: ' + role + '/' + relative)
        required_metadata = {'protocol.json', 'execution.json', 'episode/verification.json', 'episode/autonomous_events.json',
                             'episode/scene.json', 'episode/trace.json', 'episode/measurements.json'}
        if set(audit['metadata_sha256']) != required_metadata:
            raise ValueError('Incomplete CRY measured metadata binding')
        if (sha(audit_path.parent / 'derived_measurements.json') != audit['derived_measurements_sha256']
                or audit['auditor_sha256'] != plan['input_hashes']['reports/v2d_sign_development_20261113/audit_cry255_control.py']):
            raise ValueError('CRY independent raw recomputation changed')
        for relative, digest in protocol['frozen_source_hashes'].items():
            if sha(native / 'job' / relative) != digest or (relative in plan['input_hashes'] and plan['input_hashes'][relative] != digest):
                raise ValueError('CRY frozen control producer/input changed: ' + relative)
        current = dict(modules={name: protocol['frozen_source_hashes']['scripts/' + name] for name in MODULES},
                       runtime=protocol['runtime'], assets=assets(protocol), frozen_source_hashes=protocol['frozen_source_hashes'])
        if assets(protocol) != plan['expected_asset_signature'] or signature is not None and current != signature:
            raise ValueError('CRY controls do not share prospective native mechanics/runtime/assets')
        signature = current
        for label in assets(protocol):
            entry = Path(protocol[label]['path'])
            actual = {str(p.relative_to(entry.parent)): sha(p) for p in sorted(entry.parent.rglob('*')) if p.is_file()}
            if sha(entry) != protocol[label]['entrypoint_sha256'] or actual != protocol[label]['directory_file_hashes']:
                raise ValueError('Qualified CRY assets changed')
        rows.append(dict(mode=role, expected_task=ROLES[role], native_directory=str(native),
            audit_path=str(audit_path), audit_sha256=sha(audit_path), metadata_sha256=audit['metadata_sha256'],
            measured_task=verification['task_outcome'], measured_physical=verification['physics_validation']))
    return dict(schema='cry255_nine_control_native_qualification.v1', status='QUALIFIED_SCOPED_DEVELOPMENT_CONTROLS',
        anchor_clip_id=255, anchor_source_condition=ANCHOR_SOURCE, source_run=str(run),
        source_commit=plan['source_commit'], frozen_plan_sha256=sha(run / 'frozen_plan.json'),
        dispatcher_status_sha256=sha(run / 'dispatcher_status.json'),
        original_contract_sha256=BASE_SHA256[255], results=rows,
        native_signature={k: v for k, v in signature.items() if k != 'frozen_source_hashes'},
        source_persona_evaluation='PENDING_SOURCE_PERSONA_ADAPTER', primary_persona_success=None,
        evidence_kind='NINE_MEASURED_PHYSX_CONTROLS_WITH_INDEPENDENT_RAW_RECOMPUTATION', new_model_calls=0,
        scope='Task/physical evidence belongs only to clip255. Explicit sibling admission requires separate exact-source binding and rebuilt CPU mechanical equality; no transferred target outcome or persona score.')


def source_video_record(root, source):
    path = Path(root) / source['files']['video']
    if not path.is_file():
        # Released data is retained in the selected existing runtime checkout;
        # relocation changes discovery only and never the required bytes.
        from components_runtime import resolve_runtime
        path = resolve_runtime(root).root / source['files']['video']
    if sha(path) != source['provenance']['video_sha256']:
        raise ValueError('CRY released source video bytes changed')
    return dict(path=str(path.resolve()), sha256=source['provenance']['video_sha256'])


def validate_qualification(contract, root):
    root = Path(root).resolve()
    option = contract.get('native_adapter', {})
    number = option.get('clip_id')
    if number not in TARGETS or option.get('id') != ADAPTER:
        raise ValueError('CRY equivalence is explicit and limited to the five reviewed source IDs')
    original_path = base_path(root, number)
    if sha(original_path) != BASE_SHA256[number]:
        raise ValueError('Original exact-source CRY development contract changed')
    original = read(original_path)
    if {k: v for k, v in contract.items() if k != 'native_adapter'} != original:
        raise ValueError('Qualified CRY contract must preserve every original field and persona rule')
    anchor = read(base_path(root, 255))
    if sha(base_path(root, 255)) != BASE_SHA256[255]:
        raise ValueError('Anchor CRY contract changed')
    task_equal(anchor, original)
    expected = dict(id=ADAPTER, clip_id=number,
        qualification=dict(path=QUALIFICATION_PATH, sha256=QUALIFICATION_SHA256),
        anchor_clip_id=255, admission='EXACT_SOURCE_CONTROL_QUALIFIED' if number == 255 else 'TASK_MECHANICS_EQUIVALENCE_ONLY',
        target_success_inherited=False, source_persona_score_inherited=False)
    if QUALIFICATION_SHA256 is None or option != expected or sha(root / QUALIFICATION_PATH) != QUALIFICATION_SHA256:
        raise ValueError('CRY full native qualification is pending or changed')
    report = read(root / QUALIFICATION_PATH)
    if report != collect_anchor(report['source_run']):
        raise ValueError('CRY qualification no longer matches retained independent raw proof')
    from persona_bridge.v2d_sign_run import evaluation_state, source_persona_state
    evaluation_state(contract)
    source_persona_state(contract, root)
    from persona_bridge import v2d_registry as registry
    entry = next(row for row in read(root / 'motion_player/index.json')['samples'] if row['number'] == number)
    source = next(row for row in read(root / 'manifests/autsl.json')['samples'] if str(row['sample_id']) == str(entry['sample_id']))
    if (registry._condition(entry, source) != contract['source_condition']
            or registry.json_hash(source) != SOURCE_RECORD_SHA256[number]):
        raise ValueError('CRY source binding differs from released annotation')
    source_video_record(root, source)
    return report


def pin_native(contract, root, job, hand, g1, runtime):
    report = validate_qualification(contract, root)
    positive = Path(next(row['native_directory'] for row in report['results'] if row['mode'] == 'positive'))
    protocol = read(positive / 'protocol.json')
    if runtime.record() != report['native_signature']['runtime']:
        raise ValueError('CRY runtime configuration differs from qualified controls')
    for label, entry in (('external_hand_asset', Path(hand)), ('robot_body_asset', Path(g1))):
        actual = {str(path.relative_to(entry.parent)): sha(path) for path in sorted(entry.parent.rglob('*')) if path.is_file()}
        expected = report['native_signature']['assets'][label]
        if sha(entry) != expected['entrypoint_sha256'] or actual != expected['directory_file_hashes']:
            raise ValueError('CRY selected assets differ from qualified controls')
    modules = report['native_signature']['modules']
    for name, digest in modules.items():
        source = positive / 'job/scripts' / name
        if sha(source) != digest:
            raise ValueError('Qualified CRY native producer changed')
        shutil.copy2(source, Path(job) / 'scripts' / name)
    asset_protocol = {key: {**protocol[key], 'path': str(entry)} for key, entry in
                      (('external_hand_asset', Path(hand)), ('robot_body_asset', Path(g1)))}
    source = next(row for row in read(Path(root) / 'manifests/autsl.json')['samples']
                  if str(row['sample_id']) == contract['source_condition']['sample_id'])
    return dict(adapter=ADAPTER, modules=modules, source_job=str(positive / 'job'),
        target_source_video=source_video_record(root, source),
        qualification=contract['native_adapter']['qualification'], anchor_clip_id=255,
        target_clip_id=contract['native_adapter']['clip_id'], target_source_condition=contract['source_condition'],
        joint_names=read(positive / 'episode/verification.json')['joint_names'], asset_protocol=asset_protocol,
        scope='Identical native task mechanics only; anchor traces remain clip255, target task/physical/persona outcomes are not inherited.')


def verify_cpu_equivalence(job, manifest, runtime, anchor_contract, target_contract):
    """Fresh isolated rebuilds, using the actual copied native producer and assets."""
    job = Path(job)
    pin_path = job / 'cry_native_pin.json'
    records = {}
    for name, contract in (('anchor', anchor_contract), ('target', target_contract)):
        output = job / ('cry_cpu_' + name)
        command = [str(runtime.python), str(job / 'scripts/sign_cry_equivalence_probe.py'), '--job', str(job),
                   '--pin', str(pin_path), '--contract', str(contract), '--out', str(output)]
        with (job / ('cry_cpu_' + name + '.log')).open('x') as log:
            subprocess.run(command, cwd=job, env=runtime.environment(job), stdout=log, stderr=subprocess.STDOUT,
                           timeout=120, check=True)
        records[name] = read(output / 'receipt.json')
    if records['anchor']['mechanics'] != records['target']['mechanics']:
        raise ValueError('Rebuilt CRY reset/control mechanics differ; fresh physical controls required')
    anchor_scene = read(Path(read(pin_path)['source_job']).parent / 'episode/scene.json')
    # Asset discovery paths may relocate only after full directory byte equality.
    normalize_scene = lambda value: {**value, 'assets': {name: {k: v for k, v in row.items() if k != 'path'} for name, row in value['assets'].items()}}
    if normalize_scene(records['anchor']['mechanics']['scene']) != normalize_scene(anchor_scene):
        raise ValueError('Rebuilt CRY scene differs from measured anchor scene')
    return dict(schema='cry_task_mechanics_admission.v1', status='CPU_MECHANICAL_EQUIVALENCE_VERIFIED',
        anchor_clip_id=255, target_clip_id=manifest['clip_id'],
        receipts={name: {'path': 'cry_cpu_' + name + '/receipt.json', 'sha256': sha(job / ('cry_cpu_' + name) / 'receipt.json')}
                  for name in records}, mechanics_sha256=records['anchor']['mechanics_sha256'],
        target_task_success=None, target_physical_success=None, source_persona_success=None,
        new_model_calls=0, new_simulations=0,
        scope='Prospective admission to a new measured trial, not target qualification by replay or inherited outcomes.')
