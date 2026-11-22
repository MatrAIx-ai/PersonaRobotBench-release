"""Read-only measured wrist/palm endpoint residuals; not task acceptance."""
from pathlib import Path
import hashlib,json
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom

ram=Path('/dev/shm/robobench_repair50_20261019')
def matrix(p,q):
    out=np.broadcast_to(np.eye(4),(len(p),4,4)).copy()
    out[:,:3,:3]=Rotation.from_quat(np.asarray(q)[:,[1,2,3,0]]).as_matrix()
    out[:,:3,3]=p
    return out
def fixed(p,q):
    return matrix(np.array([p]),np.array([q]))[0]
def stats(x):
    return dict(maximum=float(np.max(x)),p95=float(np.percentile(x,95)),rms=float(np.sqrt(np.mean(x*x))))
rows=[]
runs=[f'mount607_solver{p}_{v}_{c}_v1' for p,v in [(16,4),(32,8)] for c in ['source','held']]
runs += [f'mount607_timestep960_16_4_{c}_v2' for c in ['source','held']]
for name in runs:
    d=ram/name
    control='held' if '_held_' in name else 'source'
    result=json.loads((d/'report.json').read_text())['samples'][0]
    path=d/'607/private_object_trace.npz';data=np.load(path,allow_pickle=False)
    t=data['time'];closed=t<=16/30+1e-9
    wrist_paths=list(data['measured_wrist_paths']);palm_paths=list(data['measured_hand_palm_paths'])
    mount=next(x for x in result['solver_convergence_probe']['fixed_mount_frames'].values() if 'right_hand' in x['body1'][0])
    wi=wrist_paths.index(mount['body0'][0]);pi=palm_paths.index(mount['body1'][0])
    w=matrix(data['measured_wrist_positions_m'][:,wi],data['measured_wrist_quaternions_wxyz'][:,wi])
    p=matrix(data['measured_hand_palm_positions_m'][:,pi],data['measured_hand_palm_quaternions_wxyz'][:,pi])
    target=matrix(data['commanded_wrist_positions_m'][:,wi],data['commanded_wrist_quaternions_wxyz'][:,wi])
    error=np.linalg.inv(w@fixed(mount['local_pos0'],mount['local_rot0_wxyz']))@(p@fixed(mount['local_pos1'],mount['local_rot1_wxyz']))
    lag=np.linalg.inv(target)@w
    relative=np.einsum('tij,tj->ti',np.linalg.inv(p),np.c_[data['position'][:,0],np.ones(len(t))])[:,:3]
    drift=np.linalg.norm(relative-relative[0],axis=1);cross=np.flatnonzero(drift>.02)
    stage=Usd.Stage.Open(str(d/'607/private_initial_scene.usdc'));cache=UsdGeom.XformCache()
    p0=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(mount['body1'][0]))).T
    b0=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Objects/basketball'))).T
    reference=(np.linalg.inv(p0)@b0)[:3,3]
    common_drift=np.linalg.norm(relative-reference,axis=1);common_cross=np.flatnonzero(common_drift>.02)
    row=dict(run=name,trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),solver=result['solver_convergence_probe'],closed_phase_end_s=16/30,
        measured_fixed_mount_translation_m=stats(np.linalg.norm(error[closed,:3,3],axis=1)),measured_fixed_mount_rotation_rad=stats(Rotation.from_matrix(error[closed,:3,:3]).magnitude()),
        actual_wrist_target_position_error_m=stats(np.linalg.norm(lag[closed,:3,3],axis=1)),actual_wrist_target_rotation_error_rad=stats(Rotation.from_matrix(lag[closed,:3,:3]).magnitude()),
        first_palm_relative_drift_over_2cm_s=float(t[cross[0]]) if len(cross) else None,maximum_closed_phase_ball_relative_drift_m=float(drift[closed].max()),
        task_outcome=result['contact_replay_outcome'],source_unchanged=result['source_file_unchanged'],
        initial_ball_in_palm_reference_m=reference.tolist(),common_initial_first_drift_over_2cm_s=float(t[common_cross[0]]) if len(common_cross) else None,
        common_initial_closed_phase_maximum_drift_m=float(common_drift[closed].max()),
        solver_iteration_attestation='Resolved USD attributes only; effective backend island counts not independently attested')
    if name.startswith('mount607_solver16_4_'):
        old=np.load(ram/f'grip607_downstroke_cap14_k50_{control}_v1/607/private_object_trace.npz',allow_pickle=False)
        row['observation_only_baseline_comparison']={k:dict(bit_identical=bool(np.array_equal(old[k],data[k])),max_abs_difference=float(np.max(np.abs(old[k]-data[k])))) for k in ['time','position','quaternion_wxyz','measured_hand_palm_positions_m','measured_hand_palm_quaternions_wxyz']}
    rows.append(row)
report=dict(scope='Actual wrist-to-palm fixed mount convergence; closed phase only for statistics; diagnostic drift not success threshold',source_arrays_or_timestamps_modified=False,full_task_acceptances=0,samples=rows)
out=ram/'mount607_solver_timestep_convergence_v2.json';out.write_text(json.dumps(report,indent=2)+'\n')
for row in rows:print(row['run'],json.dumps({k:v for k,v in row.items() if k not in ['solver','trace_sha256']}))
