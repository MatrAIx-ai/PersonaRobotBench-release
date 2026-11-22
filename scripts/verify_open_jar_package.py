"""Check published bytes, USD composition and archived execution evidence on CPU."""
import gzip
import hashlib
import json
from pathlib import Path
from pxr import Usd, UsdPhysics

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / 'motion_player/interaction/119_friction_compact_avoid'
manifest = json.loads((SCENE / 'release_manifest.json').read_text())
for row in manifest['files']:
    path = ROOT / row['path']
    assert path.is_file(), f'Missing {path}'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256'], f'Changed {path}'

stage = Usd.Stage.Open(str(SCENE / 'initial.usda'))
assert stage and not stage.GetCompositionErrors(), 'Unresolved USD composition'
assert stage.GetMetadata('upAxis') == 'Z'
assert stage.GetMetadata('metersPerUnit') == 1
assert len(stage.GetUsedLayers()) >= 15
assert sum(p.IsA(UsdPhysics.RevoluteJoint) for p in stage.Traverse()) == 43
for prim in stage.Traverse():
    if prim.IsA(UsdPhysics.Joint):
        joint = UsdPhysics.Joint(prim)
        assert not any('/World/Objects/' in str(x) for rel in [joint.GetBody0Rel(), joint.GetBody1Rel()] for x in rel.GetTargets()), f'Object attachment {prim.GetPath()}'

full = SCENE / 'evidence/compact_open_full_fast'
report = json.loads((full / 'verification.json').read_text())
audit = json.loads((full / 'contact_audit.json').read_text())
assert report['task_score']['outcome'] == 'PASS' and len(report['task_score']['checks']) == 4
assert all(row['passed'] for row in report['task_score']['checks'])
assert audit['status'] == 'PASS'
assert hashlib.sha256((SCENE / 'initial.usda').read_bytes()).hexdigest() == report['scene_sha256']
assert hashlib.sha256(gzip.decompress((full / 'trace.json.gz').read_bytes())).hexdigest() == audit['trace_sha256']
for name, digest in report['implementation_sha256'].items():
    assert hashlib.sha256((full / 'tested_scripts' / name).read_bytes()).hexdigest() == digest, f'Historical implementation {name}'
assert audit['raw_solver_velocity_hold_diagnostic_pass'] is False, 'Keep original failed diagnostic visible'
negative = json.loads((SCENE / 'evidence/compact_negative_closed/verification.json').read_text())
assert negative['task_score']['outcome'] == 'FAIL'
lift = json.loads((SCENE / 'evidence/compact_avoid_force1_lift/verification.json').read_text())
assert lift['hold_pass'] and lift['lift_pass']
print(f"PACKAGE_PASS: {len(manifest['files'])} hashes; {len(stage.GetUsedLayers())} USD layers; 43 joints; full PASS / closed FAIL / independent lift PASS")
