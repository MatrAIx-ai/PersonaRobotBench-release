"""Exact386 opt-in to the nine measured controls and explicit placement repair."""
import copy
import hashlib
import json
from pathlib import Path
import shutil

ADAPTER = 'bed386_qualified_placement_v1'
BASE = 'configs/tasks/development/wlasl_bed_humanoid_v1_clip386.json'
BASE_SHA = '5c5c9ba0364b2e0dd8c5711ac5c266f87c54edd6acef763589e56f58cc42589d'
QUALIFICATION = 'reports/v2d_sign_development_20261113/bed386_placement_native_qualification.json'
QUALIFICATION_SHA = 'b3c0934dc16033e1b9eeb4c23ef0c21b3c9f4200eccec3b8a3d3e7496dfa2ac9'
PLACEMENT_SHA = 'a4a00ed85f0e68a1b05219b9142eb05b45a3a238a821cb6bdea1ba27c86cf1eb'


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(path, expected):
    if sha(path) != expected:
        raise ValueError('Qualified BED input changed: ' + str(path))


def derive(root):
    path = Path(root) / BASE
    require(path, BASE_SHA)
    contract = copy.deepcopy(read(path))
    contract['native_adapter'] = dict(id=ADAPTER, clip_id=386,
        qualification=dict(path=QUALIFICATION, sha256=QUALIFICATION_SHA),
        placement_adapter_sha256=PLACEMENT_SHA,
        scope='Existing one-handed BED manual alternative with an explicit placement path repair. '
              'The two-handed source form remains valid; no full ASL or source-persona claim.')
    return contract


def validate_qualification(contract, root):
    root = Path(root)
    if contract != derive(root):
        raise ValueError('Exact386 contract, source or adapter option changed')
    path = root / QUALIFICATION
    require(path, QUALIFICATION_SHA)
    q = read(path)
    if (q['status'] != 'QUALIFIED_COMPLETE_ORIGINAL_TASK_CONTROLS' or q['control_count'] != 9
            or len(q['controls']) != 9 or q['anchor_clip_id'] != 386
            or q['anchor_source_condition'] != contract['source_condition']
            or q['original_contract']['sha256'] != BASE_SHA
            or q['original_controls_required'] != contract['controls_required']
            or {r['mode']: r['original_expected_task'] for r in q['controls']} != contract['controls_required']):
        raise ValueError('All nine original exact-source controls are required')
    captured = {}
    def check(path, expected):
        require(path, expected)
        captured[str(path)] = expected
    for row in q['controls']:
        if (not all(row['checks'].values()) or row['physical_success'] is not True
                or row['task_score']['outcome'] != row['original_expected_task']):
            raise ValueError('Original BED control gate failed')
        native = Path(row['native_directory'])
        for name, h in row['metadata_sha256'].items(): check(native / name, h)
        for name, h in read(native / 'protocol.json')['frozen_source_hashes'].items(): check(native / 'job' / name, h)
        for key in ('retained_audit', 'fresh_raw_audit'):
            item = row[key]; check(item['path'], item['sha256'])
            check(Path(item['path']).parent / 'derived_measurements.json', row['derived_measurements_sha256'])
    for item in q['source_evidence'].values(): check(item['path'], item['sha256'])
    for item in q['executed_helpers'].values(): check(item['path'], item['sha256'])
    for item in q['native_signature']['placement_adapter']['files'].values(): check(item['path'], item['sha256'])
    for asset in q['native_signature']['assets'].values():
        check(asset['path'], asset['entrypoint_sha256'])
        for name, h in asset['directory_file_hashes'].items(): check(Path(asset['directory']) / name, h)
    for path, h in captured.items(): require(path, h)
    return q


def pin_native(contract, root, job, manifest, runtime):
    q = validate_qualification(contract, root)
    sig = q['native_signature']
    if runtime.record() != sig['runtime']:
        raise ValueError('Qualified BED runtime configuration differs')
    for label, asset in sig['assets'].items():
        if manifest[label] != asset:
            raise ValueError('Qualified BED asset identity differs')
    positive = Path(next(r['native_directory'] for r in q['controls'] if r['mode'] == 'positive'))
    protocol = read(positive / 'protocol.json')
    files = dict(sig['modules'])
    files['sign_cry_equivalence_probe.py'] = protocol['frozen_source_hashes']['scripts/sign_cry_equivalence_probe.py']
    for name, h in files.items():
        source = positive / 'job/scripts' / name
        require(source, h); shutil.copy2(source, Path(job) / 'scripts' / name)
    item = sig['placement_adapter']['files']['sign_bed_placement_adapter.py']
    require(item['path'], PLACEMENT_SHA)
    shutil.copy2(item['path'], Path(job) / 'scripts/sign_bed_placement_adapter.py')
    files['sign_bed_placement_adapter.py'] = PLACEMENT_SHA
    actions = {r['mode']: [e['action'] for e in read(Path(r['native_directory']) / 'episode/autonomous_events.json')]
               for r in q['controls']}
    return dict(adapter=ADAPTER, clip_id=386, contract=contract,
        original_contract={k:v for k,v in contract.items() if k != 'native_adapter'},
        modules=sig['modules'], files=files, qualification=contract['native_adapter']['qualification'],
        source_video=q['source_evidence']['source_video'], runtime=sig['runtime'], assets=sig['assets'],
        scene=read(positive / 'episode/scene.json'),
        joint_names=read(positive / 'episode/verification.json')['joint_names'], original_control_actions=actions,
        target_task_success=None, target_physical_success=None, source_persona_success=None)
