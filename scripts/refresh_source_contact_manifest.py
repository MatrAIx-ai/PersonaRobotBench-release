"""Refresh the independent three-clip contact resource inventory."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);a=p.parse_args();root=a.root.resolve()
manifest=root/'motion_player/source_locked/release_manifest.json'
directories=['motion_player/source_locked','reports/source_contact_20261017','docs/assets/source_contact']
scripts=['validate_source_locked_cases_isaac.py','source_object_conditions.py','test_source_object_conditions.py',
    'build_source_object_fixture.py','export_source_object_fixture.py','render_source_object_trace.py',
    'audit_source_interpolated_clearance.py','audit_source_scene_contacts.py','audit_initial_prop_overlaps.py',
    'test_initial_prop_overlaps.py','audit_source_scene_pose_integrity.py','test_source_scene_pose_integrity.py',
    'verify_source_contact_package.py','refresh_source_contact_manifest.py','source_pose_sampling.py',
    'object_state_conditions.py','source_pour_geometry.py','build_source_pour_fixture.py']
files=[f for d in directories for f in (root/d).rglob('*') if f.is_file() and f!=manifest]
files += [root/'scripts'/name for name in scripts]+[root/'docs/source_contact_original_motion.md']
rows=[]
for path in sorted(set(files)):
    data=path.read_bytes();rows.append({'path':path.relative_to(root).as_posix(),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
manifest.write_text(json.dumps({'schema_version':'source_contact_recovery_release_v1',
    'object_condition_clip_numbers':[177,197,196],'autonomous_policy_successes_added':0,
    'ntu_payloads_included':False,'all20_completed':False,'files':rows},indent=2)+'\n')
print('SOURCE_CONTACT_INVENTORY',len(rows))
