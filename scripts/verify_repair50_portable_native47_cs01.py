"""Full-clock physical replay of private packages, distinct from task success.

Two independent shards can run on two explicitly assigned GPUs. Each worker
writes its own ledger and never restarts an existing output/control folder.
"""
from pathlib import Path
import argparse,json,hashlib,subprocess,os,traceback,shutil
import numpy as np
import pyarrow.parquet as pq

p=argparse.ArgumentParser();p.add_argument('--packages',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',type=int,required=True)
p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,default=2)
p.add_argument('--isaac-python',type=Path,required=True);a=p.parse_args()
assert 0<=a.shard<a.shards
a.output.mkdir(parents=True,exist_ok=True);ledger=a.output/f'worker_{a.shard}.json'
assert not ledger.exists(),'Inspect existing worker; never duplicate/restart from a ledger alone'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
index=json.loads((a.packages/'index.json').read_text());rows=[]
assigned=[row for row in index['samples'] if (row['id']-454)%a.shards==a.shard]
env=dict(os.environ,ISAAC_GPU_INDEX=str(a.gpu),OPENBLAS_NUM_THREADS='1',ACCEPT_EULA='Y',PYTHONPATH='',
 LD_LIBRARY_PATH='/home/myid/zl00705/envs/sonic-isaac/lib',
 XDG_CACHE_HOME='/dev/shm/robobench_source_locked20_20261016/cache',
 TMPDIR='/dev/shm/robobench_source_remaining18_20261017/tmp')
def save(active=None):
    state=dict(schema='portable_native47_physical_replay_worker_v1',shard=a.shard,gpu=a.gpu,pid=os.getpid(),
        assigned_ids=[r['id'] for r in assigned],completed_controls=rows,active=active,
        status='COMPLETED' if len(rows)==2*len(assigned) else 'RUNNING',
        full_task_acceptances=0,scope='Portable physical replay integrity and draft scoring, not causal/persona acceptance')
    tmp=ledger.with_suffix('.pending.json');tmp.write_text(json.dumps(state,indent=2));tmp.replace(ledger)
for item in assigned:
    number=item['id'];packet=a.packages/item['package_relative_path']
    assert sha(packet/'manifest.json')==item['manifest_sha256']
    manifest=json.loads((packet/'manifest.json').read_text())
    bundle,=(packet/'input/motion_player/bundles').iterdir()
    with np.load(bundle/'motion.npz',allow_pickle=False) as z:clock=z['target_times_seconds'].copy()
    data=pq.ParquetFile(packet/'source_inputs/processed.parquet').read(columns=[
        'left_robot_finger_joint_names','right_robot_finger_joint_names',
        'robot_left_finger_joints','robot_right_finger_joints']).to_pylist()[0]
    joints={}
    for side in ('left','right'):
        values=np.asarray(data['robot_'+side+'_finger_joints'])
        for j,name in enumerate(data[side+'_robot_finger_joint_names']):joints[name]=values[:,j]
    assert len(joints)==44
    for mode in ('source','held'):
        assert shutil.disk_usage(a.output).free>3*1024**3
        output=(a.output/str(number)/mode).resolve();assert not output.exists()
        log=a.output/f'{number}_{mode}.log'
        cmd=[str(a.isaac_python),str(packet/'run.py'),'--mode',mode,'--output',str(output)]
        row=dict(id=number,mode=mode,evidence_link=item['evidence_link'],
            package_manifest_sha256=item['manifest_sha256'],physical_replay_integrity=False,
            physical_task_success='NOT_VALIDATED',persona_success='NOT_VALIDATED',full_task_acceptance=False)
        with log.open('x') as stream:
            worker=subprocess.Popen(cmd,cwd=packet,env=env,stdout=stream,stderr=subprocess.STDOUT)
            save(dict(id=number,mode=mode,worker_pid=worker.pid,command=cmd))
            code=worker.wait()
        row['process_exit']=code
        try:
            assert code==0,'Package worker failed'
            report=json.loads((output/'report.json').read_text())
            assert report['status']=='MEASURED_PHYSICAL_CONTACT_REPLAY'
            assert report['source_frames']==len(clock) and report['native_clock_sha256']==hashlib.sha256(clock.tobytes()).hexdigest()
            assert report['input_motion_sha256']==manifest['source_motion_sha256']
            assert report['source_finger_actuation']['portable_source_paths']['original_absolute_path_fallback'] is False
            assert report['collision_enabled_count']>0 and report['collision_disabled_count']==0
            assert all(report[k]==0 for k in ['object_runtime_pose_commands','object_runtime_velocity_commands','external_object_forces','hand_object_constraints'])
            trace=output/'private_measured_trace.npz';assert sha(trace)==report['measured_trace_sha256']
            with np.load(trace,allow_pickle=False) as z:
                for name in z.files:
                    if z[name].dtype.kind in 'fci':assert np.isfinite(z[name]).all(),name
                expected=np.stack([joints[name] for name in z['finger_joint_names'].tolist()],axis=1)
                expected=expected[1:] if mode=='source' else np.broadcast_to(expected[0],expected[1:].shape)
                assert np.array_equal(z['source_finger_joint_references_rad_native'],expected),'Native controller references changed'
                assert np.array_equal(z['finger_readback_times_seconds'],clock[1:])
                assert abs(float(z['time'][-1])-float(clock[-1]))<1e-10 and np.all(np.diff(z['time'])>0)
                samples=len(z['time'])
            score=json.loads((output/'authored_draft_score_v2.json').read_text())
            row.update(physical_replay_integrity=True,native_frames=len(clock),substeps=samples,
                reference_joint_arrays_bit_identical=True,source_clock_bit_identical=True,
                report_sha256=sha(output/'report.json'),measured_trace_sha256=sha(trace),
                authored_draft_task_outcome=score['task_outcome'],draft_failed_checks=score.get('failed_checks'),
                held_false_positive_flag=mode=='held' and score.get('success') is True,
                maximum_source_wrist_position_readback_error_m=report.get('maximum_source_hand_position_readback_error_m'))
        except Exception:
            row['error']=traceback.format_exc()
        rows.append(row);save()
        print('PORTABLE_REPLAY',number,mode,row['physical_replay_integrity'],row.get('authored_draft_task_outcome'),flush=True)
