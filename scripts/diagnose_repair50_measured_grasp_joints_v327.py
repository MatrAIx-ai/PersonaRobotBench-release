"""Recover physical finger angles from measured link rotations, read-only.

Motor effort below is only a finite-difference PD estimate, not measured force.
No source edits, scene commands, success scoring or controller changes occur.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd
from interaction_geometry import joint_graph
p=argparse.ArgumentParser();p.add_argument('--trial',type=Path,required=True)
p.add_argument('--finger-adapter',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
files=[a.trial/'private_object_trace.npz',a.trial/'private_initial_scene.usdc',a.trial/'result.json',a.finger_adapter,Path(__file__),Path(__import__('interaction_geometry').__file__)]
dependencies={str(f):sha(f) for f in files}
result=json.loads(files[2].read_text());record=json.loads(a.finger_adapter.read_text())
assert result['source_motion_replayed'] is True,'This diagnostic requires source execution, not a held/no-action control'
assert record['source_motion_sha256']==result['source_motion_sha256']
assert record==result['inferred_finger_adapter'],'Finger reference/configuration differs from the recorded physical execution'
stage=Usd.Stage.Open(str(files[1]));_,graph=joint_graph(stage)
with np.load(files[0],allow_pickle=False) as z:trace={k:z[k] for k in z.files}
t=trace['time'];assert np.all(np.diff(t)>0)
poses={str(name):Rotation.from_quat(trace['dynamic_finger_quaternions_wxyz'][:,i,[1,2,3,0]]).as_matrix() for i,name in enumerate(trace['dynamic_finger_body_paths'])}
for i,name in enumerate(trace['measured_hand_palm_paths']):poses[str(name)]=Rotation.from_quat(trace['measured_hand_palm_quaternions_wxyz'][:,i,[1,2,3,0]]).as_matrix()
rows=[];actuals=[];references=[];names=[]
for parent,child,name,j0,j1,axis in graph:
    if not axis or not name.startswith('right_hand_'):continue
    assert parent in poses and child in poses
    # R_parent * J0 * Rot(axis,q) = R_child * J1.
    rel=(poses[parent]@j0[:3,:3]).transpose(0,2,1)@poses[child]@j1[:3,:3]
    ax='XYZ'.index(axis);i=(ax+1)%3;k=(ax+2)%3
    q=np.unwrap(np.arctan2(rel[:,k,i],rel[:,i,i]))
    reference=np.interp(t,record['times_seconds'],record['finger_positions_rad'][name])
    q+=2*np.pi*np.round((reference[0]-q[0])/(2*np.pi))
    reconstructed=Rotation.from_rotvec(q[:,None]*np.eye(3)[ax]).as_matrix()
    axis_error=Rotation.from_matrix(reconstructed.transpose(0,2,1)@rel).magnitude()
    command=reference+record.get('finger_drive_preload_rad',{}).get(name,0.)
    closed=np.abs(reference-record['finger_positions_rad'][name][0])<1e-9
    end=np.flatnonzero(~closed);stop=int(end[0]) if len(end) else len(t)
    error=q-command;initial=error[:stop]
    profile=result['dynamic_finger_actuation'];assert profile['gain_units']=='SI_RADIANS'
    estimate=profile['stiffness']*(command-q)-profile['damping']*np.gradient(q,t)
    cap=profile['max_torque_Nm']
    rows.append(dict(joint=name,constant_reference_prefix_end_s=float(t[stop-1]),constant_reference_prefix_max_absolute_drive_target_error_rad=float(abs(initial).max()),constant_reference_prefix_target_error_rmse_rad=float(np.sqrt(np.mean(initial**2))),constant_reference_prefix_actual_min_rad=float(q[:stop].min()),constant_reference_prefix_actual_max_rad=float(q[:stop].max()),constant_reference_prefix_max_error_time_s=float(t[np.argmax(abs(initial))]),maximum_off_axis_joint_constraint_rotation_rad=float(axis_error.max()),constant_reference_prefix_estimated_PD_effort_over_cap_samples=int(np.count_nonzero(abs(estimate[:stop])>cap)),estimated_effort_is_not_measured_motor_torque=True))
    names.append(name);actuals.append(q);references.append(command)
assert len(rows)==7 and all(sha(Path(f))==h for f,h in dependencies.items())
out=dict(status='MEASURED_ROTATION_BASED_JOINT_DIAGNOSTIC_NOT_TASK_ACCEPTANCE',number=result['number'],dependencies=dependencies,source_motion_or_scene_modified=False,rows=rows,reference_prefix_scope='constant_reference_prefix only means the reference retains its initial joint angle; it is not an actual grasp/contact interval and may include samples after ball release',effort_estimation_scope='K*error-D*finite_difference_joint_velocity, no engine effort measurement; not a torque feasibility certificate or a demonstrated cause of grip loss',joint_reconstruction_scope='Measured right dynamic link/palm rotations and bound USD joint frames; off-axis residual is reported, not discarded')
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='dependencies'},indent=2))
