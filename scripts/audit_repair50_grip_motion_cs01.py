"""Measured slip/contact/joint tracking diagnostic; not a task acceptance shortcut."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd
from interaction_geometry import joint_graph

p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
p.add_argument('--adapter',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
(a.output/'audit_snapshot.py').write_bytes(Path(__file__).read_bytes())
report=json.loads((a.run/'report.json').read_text());r=next(x for x in report['samples'] if x['number']==607)
assert r['measurement_schema']=='sports_physical_state_v2'
trace=a.run/'607/private_object_trace.npz';assert hashlib.sha256(trace.read_bytes()).hexdigest()==r['measured_trace_sha256']
with np.load(trace,allow_pickle=False) as archive:x={k:archive[k].copy() for k in archive.files}
t=x['time'];assert np.diff(t).min()>0
hand=x['hand_force'][:,0,1];touch=hand>.05;contact=np.flatnonzero(touch)
last=float(t[contact[-1]]) if len(contact) else None
palm_i=x['measured_hand_palm_paths'].tolist().index('/World/Robot/right_hand/right_hand_palm_link')
palm=np.broadcast_to(np.eye(4),(len(t),4,4)).copy();palm[:,:3,3]=x['measured_hand_palm_positions_m'][:,palm_i]
palm[:,:3,:3]=Rotation.from_quat(x['measured_hand_palm_quaternions_wxyz'][:,palm_i][:,[1,2,3,0]]).as_matrix()
relative=np.einsum('tji,tj->ti',palm[:,:3,:3],x['position'][:,0]-palm[:,:3,3])
relative_drift=np.linalg.norm(relative-relative[0],axis=1)
velocity=np.gradient(palm[:,:3,3],t,axis=0);acceleration=np.gradient(velocity,t,axis=0)
angular_steps=(Rotation.from_matrix(palm[1:,:3,:3])*Rotation.from_matrix(palm[:-1,:3,:3]).inv()).as_rotvec()/np.diff(t)[:,None]
adapter=json.loads(a.adapter.read_text());stage=Usd.Stage.Open(str(a.run/'607/private_initial_scene.usdc'));_,graph=joint_graph(stage)
paths=x['dynamic_finger_body_paths'].tolist();poses=np.broadcast_to(np.eye(4),(len(t),len(paths),4,4)).copy()
poses[:,:,:3,3]=x['dynamic_finger_positions_m'];poses[:,:,:3,:3]=Rotation.from_quat(x['dynamic_finger_quaternions_wxyz'][...,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(len(t),len(paths),3,3)
joint_rows=[];errors=[]
early=t<=min(.35,t[-1])
for parent,child,name,j0,j1,axis in graph:
    if child not in paths or not axis:continue
    if parent in paths:pp=poses[:,paths.index(parent)]
    else:
        assert parent.endswith('right_hand_palm_link');pp=palm
    cp=poses[:,paths.index(child)];local=np.linalg.inv(pp@j0)@(cp@j1)
    vector=Rotation.from_matrix(local[:,:3,:3]).as_rotvec();actual=np.unwrap(vector[:,'XYZ'.index(axis)])
    values=adapter['finger_positions_rad'][name]
    target=np.interp(t,adapter['times_seconds'],values) if adapter['schema']=='inferred-dex3-native-times-v1' else np.full(len(t),values)
    target+=adapter.get('finger_drive_preload_rad',{}).get(name,0.)
    error=actual-target;errors.append(error)
    joint_rows.append(dict(joint=name,axis=axis,rmse_before_035s_rad=float(np.sqrt(np.mean(error[early]**2))),
        maximum_error_before_035s_rad=float(abs(error[early]).max()),
        maximum_offaxis_rotation_rad=float(np.linalg.norm(np.delete(vector,'XYZ'.index(axis),axis=1),axis=1).max())))
force=x['hand_force_by_link'][:,0];force_names=x['hand_force_link_paths'].tolist();per_link=[]
for i,name in enumerate(force_names):
    if '/right_hand/' not in name:continue
    active=np.flatnonzero(force[:,i]>.05)
    per_link.append(dict(path=name,peak_normal_contact_force_N=float(force[:,i].max()),last_contact_above_005N_s=float(t[active[-1]]) if len(active) else None))
samples=[]
for when in [.02,.1,.2,.3,.3333333333,.4,.5]:
    k=int(np.argmin(abs(t-when)));samples.append(dict(time_s=float(t[k]),hand_normal_contact_force_N=float(hand[k]),
        ball_relative_to_palm_m=relative[k].tolist(),relative_ball_drift_m=float(relative_drift[k]),
        measured_palm_speed_m_s=float(np.linalg.norm(velocity[k])),measured_palm_acceleration_m_s2=float(np.linalg.norm(acceleration[k]))))
out=dict(id=607,status='MEASURED_CONTACT_LOSS_DIAGNOSTIC',scope='Actual palm/object/finger readback and normal contact forces; not motor-torque saturation proof',
    evidence_link='https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html#clip-607',
    trace_sha256=r['measured_trace_sha256'],driver_sha256=r['validator_script_sha256'],
    source_motion_replayed=r['source_motion_replayed'],source_keyframes=r['original_keyframe_count'],
    source_motion_sha256=r['source_motion_sha256'],source_clock_sha256=r['original_timestamp_sha256'],
    source_arrays_or_timestamps_modified=False,diagnostic_contact_force_N=.05,last_hand_contact_s=last,
    maximum_palm_speed_before_035s_m_s=float(np.linalg.norm(velocity[early],axis=1).max()),
    maximum_palm_acceleration_before_035s_m_s2=float(np.linalg.norm(acceleration[early],axis=1).max()),
    maximum_palm_angular_speed_before_035s_rad_s=float(np.linalg.norm(angular_steps[t[1:]<=.35],axis=1).max()),
    per_link_contact=per_link,joint_tracking=joint_rows,sampled_motion_phase=samples,
    task_outcome=r['contact_replay_outcome'],task_acceptance=False)
(a.output/'report.json').write_text(json.dumps(out,indent=2))
np.savez_compressed(a.output/'private_diagnostic_arrays.npz',time=t,palm_speed=np.linalg.norm(velocity,axis=1),palm_acceleration=np.linalg.norm(acceleration,axis=1),
    relative_ball_drift_m=relative_drift,hand_normal_contact_force_N=hand,joint_error_rad=np.array(errors).T)
print(json.dumps({k:out[k] for k in ['last_hand_contact_s','maximum_palm_speed_before_035s_m_s','maximum_palm_acceleration_before_035s_m_s2','maximum_palm_angular_speed_before_035s_rad_s','joint_tracking','sampled_motion_phase']},indent=2))
