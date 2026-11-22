"""Verify the contact diagnostic package; this never awards overall benchmark success."""
import argparse,ast,hashlib,json,subprocess
from pathlib import Path
import numpy as np
from pxr import Usd,UsdPhysics

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--git-index',action='store_true');a=p.parse_args();root=a.root.resolve()
manifest_path=root/'motion_player/source_locked/release_manifest.json'
manifest=json.loads(manifest_path.read_text());assert manifest['autonomous_policy_successes_added']==0 and not manifest['ntu_payloads_included']
paths={manifest_path.relative_to(root).as_posix()}
for item in manifest['files']:
    path=(root/item['path']).resolve();assert path.is_relative_to(root) and path.is_file();data=path.read_bytes()
    assert len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256'],item['path']
    if path.suffix=='.py':ast.parse(data.decode('utf-8'))
    assert path.suffix not in ['.npz','.usdc'], 'Do not embed robot/NTU trajectories'
    paths.add(item['path'])
public=root/'reports/source_contact_20261017';summary=json.loads((public/'summary.json').read_text())
def verify_tested_script(name,digest):
    recorded=(public/'tested_scripts'/name).read_bytes()
    assert hashlib.sha256(recorded).hexdigest()==digest,name
    canonical=(root/'scripts'/name).read_bytes()
    # Git's LF normalization is not an implementation change. Preserve the
    # exact CS01 bytes separately and permit this one explicit conversion.
    assert recorded.replace(b'\r\n',b'\n')==canonical.replace(b'\r\n',b'\n'),name
assert summary['new_object_condition_pass_clips']==[177,197,196] and not summary['all20_completed']
assert len(summary['remaining_cases_without_qualified_original_motion_outcome'])==15
assert not summary['holding_constraints'] and not summary['ntu_payloads_included']
for record in summary['cases']:
    n=record['number'];folder=root/record['fixture'];fixture=json.loads((folder/'fixture.json').read_text());usd=folder/'fixture.usda'
    assert fixture['sample'].startswith('actionsense/') and n in [177,197,196]
    assert hashlib.sha256(usd.read_bytes()).hexdigest()==fixture['fixture_sha256']==record['fixture_sha256']
    stage=Usd.Stage.Open(str(usd));assert stage and not stage.GetPrimAtPath('/World/Actors')
    assert not stage.GetRootLayer().subLayerPaths and not stage.GetRootLayer().GetExternalReferences()
    for prim in stage.Traverse():
        assert not prim.IsA(UsdPhysics.Joint)
        assert all(not attr.GetTimeSamples() for attr in prim.GetAttributes())
    times=fixture['source_timestamps_s'];assert len(times)==176 and np.all(np.diff(times)>0)
    assert not fixture['shared_scene_persona_eligible'] and not record['grasp_or_lift_validated']
    for trial in record['trials']:
        location=public/str(n)/trial['run_id'];report=json.loads((location/'validation.json').read_text())
        frozen=trial['run_id']=='frozen480';assert report['no_action_control']==frozen
        assert report['source_file_unchanged'] and report['implementation_files_unchanged']
        assert report['source_animation_readback']==report['source_command_readback']=='PASS'
        assert report['full_source_clip_completed'] and not report['unrecorded_warmup_steps']
        assert report['all_link_frame_checks']==16896 and report['source_after_physics_max_position_error_m']<1e-5
        assert report['motion_sha256_before']==report['motion_sha256_after']==fixture['motion_sha256']==record['motion_sha256']
        assert report['object_condition_diagnostic']['task_outcome']==trial['outcome']==('FAIL' if frozen else 'PASS')
        for name,digest in report['implementation_sha256'].items():
            verify_tested_script(name,digest)
        objects=json.loads((location/'object_trace.json').read_text())
        assert [f['t'] for f in objects['frames']]==times
        assert np.isfinite([f['positions_m'] for f in objects['frames']]).all()
    provenance=json.loads((root/f'docs/assets/source_contact/{n}/render_provenance.json').read_text())
    assert provenance['source_hash']==fixture['motion_sha256']
    assert provenance['object_trace_sha256']==hashlib.sha256((public/str(n)/'default480/object_trace.json').read_bytes()).hexdigest()
for name in ['native_pose_readback.json','initial_prop_clearance.json','sampled_furniture_clearance.json']:
    rows=json.loads((public/name).read_text());assert {r['number'] for r in rows}=={177,197,196} and all(r['status']=='PASS' for r in rows)
for n in [120,159]:
    report=json.loads((public/f'pour_regression/{n}/validation.json').read_text());assert report['object_condition_diagnostic']['task_outcome']=='PASS' and report['implementation_files_unchanged']
    for name,digest in report['implementation_sha256'].items():verify_tested_script(name,digest)
if a.git_index:
    staged={}
    for entry in subprocess.check_output(['git','ls-files','-s','-z'],cwd=root).split(b'\0'):
        if entry:
            metadata,name=entry.split(b'\t',1);staged[name.decode()]=metadata.split()[1].decode()
    for relative in paths:
        data=(root/relative).read_bytes();blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest();assert staged.get(relative)==blob,relative
print('SOURCE_CONTACT_PACKAGE_PASS',len(paths),'files; 3 fixtures; 15 run/control reports; 2 pouring regressions; not all20 complete')
