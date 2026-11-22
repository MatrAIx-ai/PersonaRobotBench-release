"""Complete original HEAVY control proof; no inherited source-persona outcome."""
import ast
import builtins
import hashlib
from pathlib import Path
import shutil
import types

from sign_cry_qualification import sha, read

BASE = 'configs/tasks/development/autsl_heavy_humanoid_v1_clip253.json'
BASE_SHA256 = '47cecdd277e7864fa0f55a88a7f32223c2591dfc4a0ab565dedc839652087c79'
QUALIFICATION_PATH = 'reports/v2d_sign_development_20261113/heavy_original_twelve_control_qualification.json'
QUALIFICATION_SHA256 = '0388ba812b1644a2d1bcbf8047e4a54e445a041077a058ef75a4f8985e67dc2f'
COLLECTOR = 'reports/v2d_sign_development_20261113/qualify_heavy_task_completion.py'
COLLECTOR_SHA256 = '06de1b8281f7ba87876ed462f6dbab2fc64a5093ed39e434de60f832cf0b0008'
DEPENDENCIES = {
    'scripts/bind_sign_source_contracts.py': 'eae202f25822aaa423ef05bb6134b7747c8e71dd13499584d6afa69efbeb15a3',
    'scripts/sign_cry_equivalence_probe.py': '00bbf0f254cc486a6fb26ef945a89148b83af9ebcb7a38d158c573d7852380c6',
    'reports/v2d_sign_development_20261113/heavy_task_control_audit.py': '3116b0b30be9c3f0ddf35effaf84d0a9b1a22568d12da0f20d0952b1e3de1a9f',
}


def load_collector(root):
    """Compile verified proof code; neither pyc nor preloaded helpers are used."""
    root = Path(root)
    sources = {}
    for relative, digest in {**DEPENDENCIES, COLLECTOR: COLLECTOR_SHA256}.items():
        sources[relative] = (root / relative).read_bytes()
        if hashlib.sha256(sources[relative]).hexdigest() != digest:
            raise ValueError('Executed HEAVY proof dependency changed: ' + relative)
    # Only this frozen literal is consumed from the general binding module.
    tree = ast.parse(sources['scripts/bind_sign_source_contracts.py'])
    assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'IMMUTABLE_FIELDS' for target in node.targets))
    overrides = {'bind_sign_source_contracts': types.SimpleNamespace(IMMUTABLE_FIELDS=ast.literal_eval(assignment.value))}
    def verified_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name in overrides:
            return overrides[name]
        return builtins.__import__(name, globals, locals, fromlist, level)
    for relative in ('scripts/sign_cry_equivalence_probe.py',
                     'reports/v2d_sign_development_20261113/heavy_task_control_audit.py', COLLECTOR):
        path = root / relative
        module = types.ModuleType(path.stem)
        module.__file__, module.__package__ = str(path.resolve()), ''
        module.__dict__['__builtins__'] = {**vars(builtins), '__import__': verified_import}
        exec(compile(sources[relative], str(path.resolve()), 'exec'), module.__dict__)
        overrides[path.stem] = module
    return module


def anchor(root):
    root = Path(root)
    if sha(root / BASE) != BASE_SHA256:
        raise ValueError('Original HEAVY anchor contract changed')
    contract = read(root / BASE)
    contract['native_adapter'] = dict(id='heavy_complete_task_anchor_v1', clip_id=253,
        qualification=dict(path=QUALIFICATION_PATH, sha256=QUALIFICATION_SHA256),
        anchor_clip_id=253, admission='COMPLETE_ORIGINAL_TASK_CONTROLS',
        target_success_inherited=False, source_persona_score_inherited=False)
    return contract


def validate_qualification(contract, root):
    root = Path(root).resolve()
    if contract != anchor(root):
        raise ValueError('HEAVY qualified anchor must preserve every original field')
    if sha(root / QUALIFICATION_PATH) != QUALIFICATION_SHA256 or sha(root / COLLECTOR) != COLLECTOR_SHA256:
        raise ValueError('Complete HEAVY proof or its collector changed')
    report = read(root / QUALIFICATION_PATH)
    module = load_collector(root)
    if report != module.collect(report['source_run']):
        raise ValueError('Complete twelve-control HEAVY proof no longer matches measured raw evidence')
    return report


def pin_native(contract, root, job, hand, g1, runtime):
    report = validate_qualification(contract, root)
    positive = Path(next(row['native_directory'] for row in report['results'] if row['mode'] == 'positive'))
    signature = report['native_signature']
    if runtime.record() != signature['runtime']:
        raise ValueError('HEAVY runtime differs from complete qualified controls')
    for label, entry in (('external_hand_asset', Path(hand)), ('robot_body_asset', Path(g1))):
        actual = {str(p.relative_to(entry.parent)): sha(p) for p in sorted(entry.parent.rglob('*')) if p.is_file()}
        expected = signature['assets'][label]
        if sha(entry) != expected['entrypoint_sha256'] or actual != expected['directory_file_hashes']:
            raise ValueError('HEAVY selected assets differ from complete qualified controls')
    for name, digest in signature['modules'].items():
        source = positive / 'job/scripts' / name
        if sha(source) != digest:
            raise ValueError('Qualified HEAVY native source changed')
        shutil.copy2(source, Path(job) / 'scripts' / name)
    return dict(adapter='heavy_complete_task_anchor_v1', modules=signature['modules'],
        source_job=str(positive / 'job'), qualification=contract['native_adapter']['qualification'],
        scope='All twelve original measured task controls, preserving original253/214 attribution; no persona qualification or target outcome transfer.')
