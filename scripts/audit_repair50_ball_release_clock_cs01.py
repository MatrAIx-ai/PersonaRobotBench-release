"""Measured contact timing and a rigid-palm transport diagnostic, not a bound.

Do not turn the estimated best release time into new robot commands. Finger
impulses and compliance are omitted; the ballistic height is not infeasibility
proof. Source states and archived motion are read-only.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom

p=argparse.ArgumentParser();p.add_argument('--trial',type=Path,nargs='+',required=True)
p.add_argument('--output',type=Path,required=True);a=p.parse_args();assert not a.output.exists()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rows=[]
for folder in a.trial:
    result_file=folder/'result.json';result=json.loads(result_file.read_text())
    file=folder/'private_object_trace.npz';assert sha(file)==result['measured_trace_sha256']
    assert result['source_motion_replayed'] and result['source_file_unchanged'] and not result['source_keyframes_and_timestamps_edited']
    assert result['objects_runtime_pose_commands']==result['external_object_forces']==result['hand_object_constraints']==0
    stage=Usd.Stage.Open(str(folder/'private_initial_scene.usdc'));cache=UsdGeom.XformCache()
    palm='/World/Robot/right_hand/right_hand_palm_link'
    matrix=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(palm))).T
    ball=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Objects/basketball'))).T[:3,3]
    local=(ball-matrix[:3,3])@matrix[:3,:3]
    with np.load(file,allow_pickle=False) as z:
        times=z['time'];j=z['names'].tolist().index('basketball')
        pos=z['position'][:,j];vel=z['linear_velocity'][:,j]
        force=z['hand_force'][:,j].sum(axis=-1)
        pp=z['measured_hand_palm_positions_m'][:,1]
        qq=z['measured_hand_palm_quaternions_wxyz'][:,1]
        assert len(pp)==len(times)
    point=Rotation.from_quat(qq[:,[1,2,3,0]]).apply(local)+pp
    point_velocity=np.gradient(point,times,axis=0)
    height=point[:,2]+np.maximum(point_velocity[:,2],0)**2/(2*9.81)
    best=int(np.argmax(height));gap=np.linalg.norm(pos-point,axis=1)
    # Report intervals verbatim; selector is a diagnostic, not a new task gate.
    edges=np.diff(np.r_[False,force>.05,False].astype(int))
    episodes=[dict(start_s=float(times[start]),end_s=float(times[end-1]))
              for start,end in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))]
    rows.append(dict(number=result['number'],result_sha256=sha(result_file),trace_sha256=sha(file),
        contact_selector_N=.05,measured_hand_contact_episodes=episodes,
        measured_ball_peak_world_z_m=float(pos[:,2].max()),measured_ball_peak_upward_velocity_m_s=float(vel[:,2].max()),
        rigid_palm_point_peak_upward_velocity_m_s=float(point_velocity[:,2].max()),
        rigid_palm_ballistic_peak_world_z_m=float(height[best]),rigid_palm_peak_time_s=float(times[best]),
        maximum_measured_ball_to_rigid_palm_point_distance_m=float(gap.max()),
        source_motion_sha256=result['source_motion_sha256'],original_timestamp_sha256=result['original_timestamp_sha256'],
        task_success=result['contact_replay_outcome']['success'],new_robot_reference_generated=False,
        limitation='Rigid transport diagnostic omits finger work, friction, compliance, hand impulse and aerodynamic effects; no feasibility bound or release command'))
with a.output.open('x') as f:json.dump(dict(schema='ball_release_clock_diagnostic_v1',source_arrays_or_timestamps_changed=False,samples=rows),f,indent=2)
print(json.dumps(rows))
