"""Measured source/held diagnostic pair with identical source-derived initial object twist.

Full source-clock hand geometry is a prerequisite, not a physical task pass.
No source/body/wrist edits, object constraints, runtime prop poses or forces.
"""
from pathlib import Path
import argparse,hashlib,json,os,subprocess
from fit_sports_initial_contact import source_for

p=argparse.ArgumentParser()
p.add_argument('--number',type=int,choices=[606,607],required=True)
p.add_argument('--preparation',type=Path,required=True)
p.add_argument('--geometry',type=Path,required=True)
p.add_argument('--wrists',type=Path,required=True)
p.add_argument('--gpu',type=int,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
root=Path(__file__).resolve().parents[1]
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
source,motion,digest=source_for(a.number)
fingers=a.preparation/'finger_adapter.json'
scene=a.preparation/'scene'/f'{a.number:03d}'
geometry=json.loads((a.geometry/'report.json').read_text())
assert geometry['number']==a.number and geometry['overlap_step_count']==0
assert geometry['source_motion_sha256']==digest
assert geometry['finger_adapter_sha256']==sha(fingers)
assert geometry['wrist_adapter_sha256']==sha(a.wrists)
assert not geometry['source_arrays_or_timestamps_modified']
finger_record=json.loads(fingers.read_text())
preload=finger_record.get('finger_drive_preload_rad',{})
assert isinstance(preload,dict)
# Geometry prerequisites cover the numeric references, not loaded drive targets.
# Actual dynamic finger-pose audit is mandatory for this explicit preload run.

files=[motion,fingers,a.wrists,a.geometry/'report.json',a.preparation/'report.json',
       scene/'initial.usdc',scene/'fit.json',scene/'private_scoring_config.json']
helpers=['validate_sports_scene_replay_isaac.py','sports_object_scoring.py','inferred_finger_adapter.py',
         'inferred_wrist_adapter.py','source_pose_sampling.py','inferred_finger_drives.py',
         'interaction_geometry.py','sports_scene_setup.py','task_model_overlay.py']
files += [root/'scripts'/name for name in helpers]
deps={str(path):sha(path) for path in files}
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'runner_snapshot.py').write_bytes(Path(__file__).read_bytes())
for name in helpers:(a.output/(name+'.snapshot')).write_bytes((root/'scripts'/name).read_bytes())
env=dict(os.environ,ISAAC_GPU_INDEX=str(a.gpu),OPENBLAS_NUM_THREADS='1',ACCEPT_EULA='Y',PYTHONPATH='',
    LD_LIBRARY_PATH='/home/myid/zl00705/envs/sonic-isaac/lib',
    XDG_CACHE_HOME='/dev/shm/robobench_source_locked20_20261016/cache',
    TMPDIR='/dev/shm/robobench_source_remaining18_20261017/tmp')
rows=[]
for mode in ('source','held'):
    assert all(sha(Path(path))==s for path,s in deps.items())
    output=a.output/mode
    cmd=['/home/myid/zl00705/envs/sonic-isaac/bin/python',str(root/'scripts/validate_sports_scene_replay_isaac.py'),
         '--numbers',str(a.number),'--output',str(output),'--fitted-objects',str(a.preparation/'scene'),
         '--wrist-adapter',str(a.wrists),'--finger-adapter',str(fingers),'--dynamic-fingers',
         '--finger-max-torque','1.4','--match-held-object-velocity','--body-interpolation','linear','--hand-interpolation','rigid-mount']
    if mode=='held':cmd+=['--no-action']
    (a.output/'progress.json').write_text(json.dumps(dict(status='RUNNING_NOT_ACCEPTED',number=a.number,
        mode=mode,command=cmd,completed_modes=rows,dependencies=deps),indent=2))
    print('PHYSICAL_CONTROL_START',a.number,mode,flush=True)
    with (a.output/(mode+'.log')).open('wb') as log:
        completed=subprocess.run(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
    assert all(sha(Path(path))==s for path,s in deps.items())
    results=output/'report.json'
    if not results.exists():
        candidates=sorted(output.glob('*/result.json'))
        assert len(candidates)==1,'Missing measured result; inspect worker log, never infer a pass'
        result=json.loads(candidates[0].read_text())
    else:
        data=json.loads(results.read_text());assert len(data['samples'])==1;result=data['samples'][0]
    drive=result['dynamic_finger_actuation']
    assert drive['stiffness']==finger_record['finger_drive_stiffness']
    assert drive['damping']==finger_record['finger_drive_damping']
    assert drive['drive_preload_rad']==preload
    assert drive['gain_units']==finger_record['finger_drive_gain_units']
    assert drive['max_torque_Nm']==1.4
    assert result['held_object_initial_twist']['method'].startswith('Derivative of actual sampled initial palm reference')
    row=dict(mode=mode,process_exit=completed.returncode,result=result)
    rows.append(row)
    print('PHYSICAL_CONTROL_FINISH',a.number,mode,result.get('status'),result.get('contact_replay_outcome'),flush=True)
assert len(rows)==2
positive=rows[0]['result'];negative=rows[1]['result']
measured_pair_valid=bool(all(r['process_exit']==0 for r in rows)
    and positive.get('source_motion_replayed') is True and negative.get('source_motion_replayed') is False
    and positive.get('initial_object_dynamics')==negative.get('initial_object_dynamics')
    and all(r.get('source_motion_sha256')==digest and r.get('source_file_unchanged') is True
            and r.get('original_timestamp_sha256')==hashlib.sha256(source['target_times_seconds'].tobytes()).hexdigest()
            and r.get('objects_runtime_pose_commands',1)==0 and r.get('external_object_forces',1)==0
            and r.get('hand_object_constraints',1)==0 for r in (positive,negative)))
pair=bool(positive.get('contact_replay_outcome',{}).get('success',False)
    and not negative.get('contact_replay_outcome',{}).get('success',False)
    and positive.get('status')=='PASS' and negative.get('status')=='PASS' and measured_pair_valid)
report=dict(number=a.number,status='MEASURED_PAIR_PASS_NOT_FULL_ACCEPTANCE' if pair else 'MEASURED_PAIR_NOT_ACCEPTED',
    dependencies=deps,samples=rows,physical_pair_pass=pair,measured_pair_integrity=measured_pair_valid,full_task_acceptance=False,
    actual_dynamic_geometry_audit_required=True,drive_preload_rad=preload,
    initial_twist='Explicit derivative of source initial sampled palm, identical in source and held controls; initial state only',source_arrays_or_timestamps_modified=False,
    all_wrist_references_unchanged=True,source_orientation_tracking='NOT_ACCEPTED',
    physical_parameter_scope='Authored uncalibrated hand profile recorded below; no hardware calibration claim',
    actual_controller_profile={k:finger_record.get(k) for k in ('finger_drive_preload_rad','finger_drive_gain_units','finger_drive_stiffness','finger_drive_damping','dynamic_finger_hands','authored_finger_contact_material')})
(a.output/'report.json').write_text(json.dumps(report,indent=2))
print('PHYSICAL_PAIR_COMPLETE',a.number,pair,flush=True)
