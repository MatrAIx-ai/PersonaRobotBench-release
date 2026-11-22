"""Check the published review joins against their underlying evidence."""
import hashlib,json
from pathlib import Path
from motion_retention_gate import POLICY
root=Path(__file__).resolve().parents[1];out=root/'reports/modeled_motion'
load=lambda p:json.loads(p.read_text())
review=load(out/'review.json');assert review['policy']==POLICY
assert len(review['samples'])==80 and len({r['number'] for r in review['samples']})==80
assert {r['number'] for r in review['samples'] if r['original_motion_object_outcome']=='PASS_WITH_LIMITS'}=={120,159,177,196,197}
assert all(r['source_archive']['status']=='PASS' and r['source_archive']['input_preservation_percent']==100 for r in review['samples'])
assert all(not r['autonomous_policy_success_validated'] for r in review['samples'])
refs=[r['historical_authored_reference'] for r in review['samples'] if r['historical_authored_reference']]
assert len(refs)==19 and all(r['retention_gate']['decision']=='BELOW_RETENTION_GATE' for r in refs)
collision=load(out/'cs01_collision_audit.json');assert collision['status']=='PASS' and collision['unique_clip_count']==80
assert all(not r['disabled_collision_or_body'] and not r['objects_without_enabled_collider'] and not r['unclassified_noncolliding_geometry'] for r in collision['variants'])
for r in load(out/'collision_audit.json')['variants']:
    assert r['scene_sha256']==hashlib.sha256((root/r['scene']).read_bytes()).hexdigest()
    assert r['scene_sha256']==next(c['scene_sha256'] for c in collision['variants'] if c['tag']==r['tag'])
physics=load(out/'physics/isaac_validation.json');assert physics['status']=='PASS' and len(physics['groups'])==2
for r in physics['groups']:
    assert r['scene_sha256']==hashlib.sha256((root/f"motion_player/task_models/groups/{r['task_group']}/initial.usda").read_bytes()).hexdigest()
    assert r['object_pose_updates']==r['external_object_forces']==r['hand_object_constraints']==0
probes=load(out/'contact_probes.json');assert probes['status']=='PASS' and len(probes['samples'])==2
assert all(r['peak_target_contact_N']>1e-3 for r in probes['samples'])
assert sum(len(r['target_shapes']) for r in probes['samples'])==21
table=(root/'docs/modeled_motion_review.md').read_text()
assert sum(line.startswith('| ') and line.split('|')[1].strip().isdigit() for line in table.splitlines())==80
print('MODELED_REVIEW_PASS: 80 archives, 80 collision-covered clips, 19 comparisons, 2 physics checks, 21 new contact surfaces')
