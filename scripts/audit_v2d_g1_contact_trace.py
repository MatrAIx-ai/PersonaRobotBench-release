"""Supplemental measured G1 contact/tracking diagnostics, never acceptance.

Read only hash-bound actual telemetry. Net robot/environment forces do not
prove absence of mesh overlap or self-contact. Solver-projected joint forces
must not be reported as isolated actuator torques.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def audit(directory):
    directory=Path(directory);report=json.loads((directory/'episode.json').read_text())
    path=directory/'measured_state.npz';sha=hashlib.sha256(path.read_bytes()).hexdigest()
    if sha!=report['trace_sha256']:raise ValueError('Trace binding mismatch')
    with np.load(path,allow_pickle=False) as z:x={k:z[k] for k in z.files}
    start=report['start_index'];t=x['time_s'][start:]
    if len(t)<2 or np.any(np.diff(t)<=0):raise ValueError('Continuous actual time required')
    p=report['provenance'];paths=p['contact_diagnostic_body_paths'];filters=p['contact_diagnostic_environment_paths']
    force=x['robot_environment_force_N'][start:]
    if force.shape!=(len(t),len(paths),len(filters),3) or not np.isfinite(force).all():raise ValueError('Invalid measured contact matrix')
    desk=[i for i,v in enumerate(filters) if v.startswith('/World/Desk/')]
    hands=[i for i,v in enumerate(paths) if '_hand/' in v];nonhands=[i for i in range(len(paths)) if i not in hands]
    norms=np.linalg.norm(force,axis=-1);body_desk=norms[:,:,desk].sum(2)
    first=lambda mask:float(t[np.flatnonzero(mask)[0]]) if np.any(mask) else None
    q=x['joint_position_rad'][start:];target=x['commanded_joint_position_rad'][start:];vel=x['joint_velocity_rad_s'][start:]
    caps=np.asarray(p['joint_max_velocities_rad_s']);err=np.max(np.abs(q-target),axis=0)
    tilt=np.arccos(np.clip(Rotation.from_quat(x['root_quaternion_wxyz'][start:,[1,2,3,0]]).apply([0,0,1])[:,2],-1,1))
    peak=np.unravel_index(np.argmax(body_desk),body_desk.shape)
    return {'status':'MEASURED_DIAGNOSTICS_NOT_ACCEPTANCE','id':report['id'],'trace_sha256':sha,
        'time_range_s':[float(t[0]),float(t[-1])],
        'first_hand_desk_net_contact_gt_0_05N_s':first(body_desk[:,hands].sum(1)>.05),
        'first_nonhand_desk_net_contact_gt_0_05N_s':first(body_desk[:,nonhands].sum(1)>.05),
        'first_root_tilt_gt_0_35rad_s':first(tilt>.35),
        'peak_body_desk_net_force_N':float(body_desk[peak]),'peak_body_desk_path':paths[peak[1]],'peak_body_desk_time_s':float(t[peak[0]]),
        'maximum_loaded_robot_environment_penetration_m':float(x['loaded_robot_environment_penetration_m'][start:].max()),
        'joint_tracking_largest_errors_rad':[{'joint':report['joint_names'][i],'maximum_abs_error_rad':float(err[i])} for i in np.argsort(err)[-8:][::-1]],
        'maximum_joint_speed_over_authored_cap_rad_s':float(np.max(np.abs(vel)-caps)),
        'maximum_joint_speed_ratio':float(np.max(np.abs(vel)/caps)),
        'max_solver_projected_joint_force_abs_Nm':float(np.abs(x['joint_projected_force_Nm'][start:]).max()),
        'missing':['robot self-contact depth and full mesh geometry audit','isolated actuator torque audit','matched successful positive physical control'],
        'warning':'Net filtered contact forces and projected joint forces have limited scope. Event order alone does not establish causation. No source-motion or persona success claimed.'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--measurement-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=audit(a.measurement_dir)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)
