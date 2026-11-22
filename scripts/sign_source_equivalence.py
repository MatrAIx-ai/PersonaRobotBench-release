"""Explicit released-source bindings to complete, unchanged sign control mechanics.

Retained controls keep their anchor identity. Admission never supplies a target
outcome, persona score, query calibration, or broad sign-recognition claim.
"""
import copy
import hashlib
import importlib
import json
from pathlib import Path
import subprocess

from bind_sign_source_contracts import IMMUTABLE_FIELDS, persona_applicability, support_history
from persona_bridge import v2d_registry as registry
from sign_source_equivalence_probe import SOURCE_METADATA

ADAPTER = 'released_sign_task_equivalence_v1'
TARGETS = {'sister': (202, 221, 222, 241, 242, 261, 262, 281, 282),
           'tree': (212, 231, 232, 251, 252, 271, 272, 291, 292), 'cry': (256, 296),
           'heavy': (213, 233, 234, 254, 273, 274)}
ANCHORS = {'sister': (201, 'configs/tasks/development/autsl_sister_humanoid_clip201_manual_v1_qualified.json', 'sign_sister201_qualification'),
           'tree': (211, 'configs/tasks/development/autsl_tree_humanoid_clip211_manual_v1_qualified.json', 'sign_tree211_qualification'),
           'cry': (255, 'configs/tasks/development/autsl_cry_humanoid_v1_clip255_task_qualified.json', 'sign_cry_qualification'),
           'heavy': (253, 'configs/tasks/development/autsl_heavy_humanoid_clip253_task_anchor.json', 'sign_heavy_task_qualification')}
# Frozen exact source/contract bytes are assigned by the reviewed inventory.
MANIFEST_SHA256 = '0008aee3c33f936ef63c348e32096654a89f3f97b7176c6d81e04be679f7c727'
SOURCE_SHA256 = {202: 'b18fb0e3d1bee4269146e3a78206be97d71f4c3e444f694bf9690d8734e326bc', 212: '783a4264bf160201a1799e1490f09d13806a79270027dcd1076ba461230512c0', 221: 'a5d8ba9cc4914716dfcf1acf3e074fe9267f975325ce300cf27f00c5b20fa016', 222: '39f26f92421a75cefcccb913ed12dfcbd75f31d5ab53fb3e8b39d3af15faebf2', 231: '6d370643c1011ecb0b650e81d4f1760b504043d214ae217a8292efa9903adb28', 232: '5638d4dd08fa2710f83a4165c3e7ab24113ac775baf2cc49b02646bc6030fcb5', 241: '401490e6f3bc77a93e4f7edb6232fd49bb71dce39f52446b76af60f67bdeff6c', 242: 'f1a13278e1183a0e9b72f4d85b9b11aaf90256f8a20252ea3e38226586b6dcda', 251: '473edf1b8095b021202347555de5983a589c6cbb90bbb87b9eda2798f7075c12', 252: '0ae047353d102b18277ed07a7fc7c00604eb54f68b4b88bf380f0a725c12cb21', 256: 'b2fae06c2e620e31988b429d10a689e85724cd2657d2efe95041a41b14aba95a', 261: 'ef50ee165beea6e6a0e9c8f16b38ef6bdd9ace8c7f40c5d3de96af0232251687', 262: 'e11cd088e0bc1e2a8479e7a299b460e323917cfd672386c342e90fbdaa1ab9f5', 271: '9ed74caf7f9c43e97b6bc3d249ce33b24de339942025f26764d4047f71e0891f', 272: '16cc14207784f5e3a8cd8895ccaace6433ac3a44dbabbae380c91b5d7e711eec', 281: 'ff5cd523afbf7126aeccc29849f77ead81fa63d64e9ab8072b4b1efbde75b2b2', 282: 'e534440572eb74b218f4cef09f404ec3cd51f4172c9fadf1059dd9220a124901', 291: '30a0daeb6af34e2586fa969f184eee2cd990dc707d3e7479b3afd1e432013e31', 292: '91678a19742af33aec5ea1258138a8ad8fe96961b1a68fa4b8c1491a12f5c7a0', 296: '7cc24e74993de4cbd43ea6b35854a3c7be57431ad0b4769648c2ec119a64c269'}
ANCHOR_SHA256 = {'tree': '37e871aca17c025cc3e2f9f9671a868f95421e339d7611b6e0aaf4324c0e7849', 'sister': '37b03b0100075b673e7f673755f7d32fd0e03a10f47d0d040080c7582ca89a38', 'cry': 'f7e674e8fdcb56186c64a1d093bc602be9f06608bd7406c4552f6214949e329c'}
CRY_BASE_SHA256 = {256: 'b269b46a0d1128616da46b164c3e2ab679b13aa3b81c5f72b543f51ef27b3a98', 296: '6512d6abe8a14730428278314f99c2294a6f44269bee64663fec39454b2b038a'}

HEAVY_BASES = {213: ('configs/tasks/autsl_heavy_humanoid_v1_clip213.json', 'a929db35125e7f7587b0fbe0ddb7d6ef12714a548b5775a2c2fb64e65a657cff'), 233: ('configs/tasks/development/autsl_heavy_humanoid_v1_clip233.json', '7b346c77769a23ac3e518b6a0cc0757a036b56ce44bfc4e3dcc80a22fb1fa61a'), 234: ('configs/tasks/development/autsl_heavy_humanoid_v1_clip234.json', '9b05938cfb203c67dbcbefede6b81e683f951d130027f4b8b7d8a5ce733d127a'), 254: ('configs/tasks/autsl_heavy_humanoid_v1_clip254.json', '116ec3f8fad268a90406b897d549455b0f9e3a6009d484642a4fe88bb04ed148'), 273: ('configs/tasks/autsl_heavy_humanoid_v1_clip273.json', '729082127379048fa0ca6c9b2231a545c2a30bdb9090563a44bfef73f8a41417'), 274: ('configs/tasks/autsl_heavy_humanoid_v1_clip274.json', '30ff136b3fde037ef362dc80aa289ffda82e185581b0d068f355720f4c7d35b1')}
SOURCE_SHA256.update({213: '4ce8d3787685df337830a07b0ef30f48b1b8e4a59a33046e07a204e13968db50', 233: '35c6459d63db86dbc7debcf743b0f7cae629d67259c0ef9af0770c83f9ad7047', 234: '3051aa6cf6d896e888627cc96ee6f84e7b8d18e673cf47f6ba3b3b6f87ce3567', 254: '4448cdf7573f9f442fc2db9636e47c5521165873a0c921eadcb0e7637c562e94', 273: 'd9f6dbc9c49a8373e5cb4b4e906e057066c52fe02dced161ac7b6becc37981aa', 274: '29d2c20a63e6537c3d7b36cedc9dcd8f6aa64ab43c2ac2bd1e42bd183bfc09c7'})
ANCHOR_SHA256['heavy'] = '02a84e3ce28a70d70d0f68518dd40957197169fe9cd64f46bf7d75a3eaa5de07'



def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def kind_for(number):
    return next((kind for kind, numbers in TARGETS.items() if number in numbers), None)


def contract_path(root, number):
    return Path(root) / f'configs/tasks/development/autsl_{kind_for(number)}_humanoid_clip{number}_task_equivalent.json'


def source_binding(root, number):
    root = Path(root)
    if kind_for(number) is None:
        raise ValueError('Sign task equivalence is limited to the explicitly reviewed targets')
    if sha(root / 'manifests/autsl.json') != MANIFEST_SHA256:
        raise ValueError('Released source/history manifest changed')
    entry = next(row for row in read(root / 'motion_player/index.json')['samples'] if row['number'] == number)
    manifest = read(root / 'manifests/autsl.json')['samples']
    source = next(row for row in manifest if row['sample_id'] == entry['sample_id'])
    if (registry.json_hash(source) != SOURCE_SHA256[number] or source['action'] != kind_for(number)
            or source['user_id'] != entry['user_id'] or source['action'] != entry['action']
            or entry['dataset'] != 'autsl' or source['split'] != 'train'):
        raise ValueError('Released exact-source identity or annotation changed')
    relative = source['files']['video']
    path = root / relative
    if not path.is_file():
        from components_runtime import resolve_runtime
        path = resolve_runtime(root).root / relative
    digest = source['provenance']['sha256']
    if sha(path) != digest:
        raise ValueError('Exact-source video bytes changed')
    return entry, source, manifest, dict(path=str(path.resolve()), sha256=digest)


def anchor_contract(root, kind):
    path = Path(root) / ANCHORS[kind][1]
    if sha(path) != ANCHOR_SHA256[kind]:
        raise ValueError('Qualified anchor contract changed')
    return read(path)


def task_equal(anchor, target):
    if any((key in anchor) != (key in target) or anchor.get(key) != target.get(key) for key in IMMUTABLE_FIELDS):
        raise ValueError('Immutable manual task fields differ; new physical controls required')
    if {key for key in anchor.keys() | target.keys() if anchor.get(key) != target.get(key)} - SOURCE_METADATA:
        raise ValueError('Differences exceed source/history/exposure metadata')


def derive(root, number):
    """Deterministic target contract; this does not admit it or write files."""
    root = Path(root)
    entry, source, manifest, video = source_binding(root, number)
    kind = kind_for(number)
    anchor = anchor_contract(root, kind)
    if kind in ('cry', 'heavy'):
        relative, expected = (HEAVY_BASES[number] if kind == 'heavy' else
            (f'configs/tasks/autsl_cry_humanoid_v1_clip{number}.json', CRY_BASE_SHA256[number]))
        original_path = root / relative
        if sha(original_path) != expected:
            raise ValueError('Original exact-source binding changed')
        target = read(original_path)
    else:
        target = copy.deepcopy(anchor)
        retained = next(row for row in read(root / 'manifests/v2d_release/criterion_retention.json')['samples'] if row['clip_id'] == number)
        applicability = persona_applicability(root, entry, source, retained)
        target.update(source_condition=registry._condition(entry, source), source_video=video,
            source_persona_applicability=applicability,
            source_persona_evaluation='PENDING_SOURCE_PERSONA_ADAPTER' if applicability['status'] == 'FROZEN_PENDING_ADAPTER' else 'N/A',
            source_persona_status=applicability['scope'], user_history=support_history(manifest, registry._condition(entry, source)),
            history_usage='Exact same-user other-gloss training records are provenance only. No source history/persona scorer is installed and no new query media was viewed for this binding.',
            manual_task_reference=dict(anchor_clip_id=ANCHORS[kind][0], contract_path=ANCHORS[kind][1],
                contract_sha256=ANCHOR_SHA256[kind], source_condition=anchor['source_condition'],
                source_video=anchor['source_video'], original_evaluation_scope=anchor['evaluation_scope']))
        scope = copy.deepcopy(anchor['evaluation_scope'])
        scope.pop('source_calibration_exposure', None)
        scope.update(reason='Explicit task-mechanics binding to the retained anchor development task. Anchor source/calibration exposure stays attributed to its original ID; no new target exposure or independent-holdout claim is made.',
                     target_calibration_or_exposure_claim=False, anchor_clip_id=ANCHORS[kind][0])
        target['evaluation_scope'] = scope
    target['native_adapter'] = dict(id=ADAPTER, clip_id=number, anchor_clip_id=ANCHORS[kind][0],
        qualification=anchor['native_adapter']['qualification'], admission='TASK_MECHANICS_EQUIVALENCE_ONLY',
        target_success_inherited=False, source_persona_score_inherited=False)
    task_equal(anchor, target)
    return target


def validate_qualification(contract, root):
    number = contract.get('native_adapter', {}).get('clip_id')
    if contract != derive(root, number):
        raise ValueError('Exact target source, pending persona, semantic reference or task contract changed')
    kind = kind_for(number)
    anchor = anchor_contract(root, kind)
    helper = importlib.import_module(ANCHORS[kind][2])
    report = helper.validate_qualification(anchor, root)
    required = anchor['controls_required']
    actual = {row['mode']: row.get('expected_outcome', row.get('expected_task')) for row in report['results']}
    if actual != required or len(report['results']) != len(required):
        raise ValueError('The complete original anchor control gate is required')
    from persona_bridge.v2d_sign_run import evaluation_state, source_persona_state
    evaluation_state(contract)
    source_persona_state(contract, root)
    return report


def pin_native(contract, root, job, hand, g1, runtime):
    report = validate_qualification(contract, root)
    number = contract['native_adapter']['clip_id']; kind = kind_for(number)
    anchor = anchor_contract(root, kind)
    helper = importlib.import_module(ANCHORS[kind][2])
    pin = helper.pin_native(anchor, root, Path(job), hand, g1, runtime)
    protocol = read(Path(pin['source_job']).parent / 'protocol.json')
    pin.update(adapter=ADAPTER, kind=kind, anchor_clip_id=ANCHORS[kind][0], target_clip_id=number,
        target_source_condition=contract['source_condition'], target_source_video=source_binding(root, number)[3],
        joint_names=read(Path(pin['source_job']).parent / 'episode/verification.json')['joint_names'],
        asset_protocol={label: {**protocol[label], 'path': str(path)} for label, path in
                        (('external_hand_asset', hand), ('robot_body_asset', g1))},
        target_contract=contract, anchor_contract=anchor,
        scope='Pinned unchanged anchor mechanics, independent target source binding; no target task/physical/persona outcome transferred.')
    return pin


def verify_cpu_equivalence(job, manifest, runtime, anchor, target):
    job = Path(job); records = {}
    for name, contract in (('anchor', anchor), ('target', target)):
        output = job / ('source_equivalence_cpu_' + name)
        command = [str(runtime.python), str(job / 'scripts/sign_source_equivalence_probe.py'), '--job', str(job),
            '--pin', str(job / 'source_equivalence_pin.json'), '--contract', str(contract), '--out', str(output)]
        with (job / ('source_equivalence_cpu_' + name + '.log')).open('x') as log:
            subprocess.run(command, cwd=job, env=runtime.environment(job), stdout=log, stderr=subprocess.STDOUT,
                           timeout=120, check=True)
        records[name] = read(output / 'receipt.json')
    if records['anchor']['mechanics'] != records['target']['mechanics']:
        raise ValueError('Rebuilt scene/reset/control mechanics differ; fresh physical controls required')
    pin = read(job / 'source_equivalence_pin.json')
    measured = read(Path(pin['source_job']).parent / 'episode/scene.json')
    normalize = lambda value: {**value, 'assets': {name: {k: v for k, v in row.items() if k != 'path'} for name, row in value['assets'].items()}}
    if normalize(records['anchor']['mechanics']['scene']) != normalize(measured):
        raise ValueError('Rebuilt scene differs from the measured anchor scene')
    return dict(schema='released_sign_cpu_task_equivalence.v1', status='CPU_MECHANICAL_EQUIVALENCE_VERIFIED',
        anchor_clip_id=pin['anchor_clip_id'], target_clip_id=pin['target_clip_id'],
        receipts={name: dict(path='source_equivalence_cpu_' + name + '/receipt.json',
                            sha256=sha(job / ('source_equivalence_cpu_' + name) / 'receipt.json')) for name in records},
        mechanics_sha256=records['anchor']['mechanics_sha256'], new_model_calls=0, new_simulations=0,
        target_task_success=None, target_physical_success=None, source_persona_success=None)
