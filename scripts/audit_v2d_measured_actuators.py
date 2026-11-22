"""Audit measured joint velocities against the recorded runtime actuator caps.

Projected solver reactions are not isolated drive torque. They are reported
only as diagnostics; this audit cannot close the drive-effort acceptance gap.
No trajectory, threshold, scene or existing score is modified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def audit(directory):
    root=Path(directory).resolve(strict=True)
    metadata=root/'episode.json';data=json.loads(metadata.read_text(encoding='utf-8'))
    trace=root/'measured_state.npz'
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if digest(trace)!=data['trace_sha256']:raise ValueError('Measured trace binding mismatch')
    if data.get('asset_scene_sha256') and digest(root/'asset_scene.usdc')!=data['asset_scene_sha256']:
        raise ValueError('Executed asset scene binding mismatch')
    with np.load(trace,allow_pickle=False) as z:
        t=np.asarray(z['time_s'],float);velocity=np.asarray(z['joint_velocity_rad_s'],float)
        positions=np.asarray(z['joint_position_rad'],float);names=z['joint_names'].tolist()
        if names!=data['joint_names']:raise ValueError('Runtime cap / trace joint order differs')
        caps=np.asarray(data['provenance']['joint_max_velocities_rad_s'],float)
        effort_caps=np.asarray(data['provenance']['joint_max_efforts_Nm'],float)
        valid=(len(t)>1 and np.isfinite(t).all() and (np.diff(t)>0).all()
               and velocity.shape==(len(t),len(names)) and positions.shape==velocity.shape
               and np.isfinite(velocity).all() and np.isfinite(positions).all()
               and caps.shape==(len(names),) and np.isfinite(caps).all() and (caps>=0).all())
        if not valid:raise ValueError('Incomplete or invalid actuator measurements')
        maximum=np.max(np.abs(velocity),axis=0)
        peak=np.argmax(np.abs(velocity),axis=0)
        finite_difference=np.max(np.abs(np.diff(positions,axis=0))/np.diff(t)[:,None],axis=0)
        start=int(data['start_index'])
        if not 0<=start<len(t):raise ValueError('Invalid task measurement start')
        task_maximum=np.max(np.abs(velocity[start:]),axis=0)
        # One microradian/s covers floating-point representation, not a physical
        # overspeed allowance. The configured caps themselves remain unchanged.
        excess=np.maximum(0.,maximum-caps);failed=excess>1e-6
        rows=[{'joint':n,'runtime_velocity_cap_rad_s':float(c),'measured_max_abs_velocity_rad_s':float(v),
               'peak_time_s':float(t[k]),'peak_in_initialization':bool(k<start),
               'task_frames_max_abs_velocity_rad_s':float(vm),'max_pose_finite_difference_velocity_rad_s':float(fd),
               'maximum_excess_rad_s':float(e),'velocity_status':'FAIL' if f else 'PASS'}
              for n,c,v,e,f,k,vm,fd in zip(names,caps,maximum,excess,failed,peak,task_maximum,finite_difference)]
        diagnostics={}
        if 'joint_projected_force_Nm' in z:
            projected=np.asarray(z['joint_projected_force_Nm'],float)
            if projected.shape!=velocity.shape or not np.isfinite(projected).all():
                raise ValueError('Invalid projected reaction diagnostics')
            diagnostics={'measured_max_abs_projected_reaction_Nm':np.max(np.abs(projected),axis=0).tolist(),
                         'configured_runtime_effort_caps_Nm':effort_caps.tolist(),
                         'comparison_to_drive_caps_performed':False}
    return {'schema':'b07_measured_actuator_audit.v1','id':data['id'],
            'episode_status':data['status'],'metadata_sha256':digest(metadata),'trace_sha256':digest(trace),
            'scope':'All recorded physics frames, including initialization; velocity cap audit only',
            'frame_count':len(t),'joint_count':len(names),'elapsed_physics_s':float(t[-1]-t[0]),
            'velocity_status':'FAIL' if failed.any() else 'PASS','failed_velocity_joint_count':int(failed.sum()),
            'maximum_velocity_excess_rad_s':float(excess.max()),'joints':rows,
            'drive_effort_status':'UNVERIFIED_NO_ISOLATED_DRIVE_TORQUE_MEASUREMENT',
            'drive_effort_gap':'get_measured_joint_efforts returns solver reactions projected on the DOF. get_applied_joint_efforts returns explicit set_joint_efforts inputs, not implicit PD-drive torque.',
            'interpretation':'Exceeding the recorded speed configuration is a measured-state acceptance concern. It does not establish a policy-command or isolated motor-drive violation; contact/solver effects and controller engineering require diagnosis.',
            'projected_reaction_diagnostics':diagnostics,
            'physical_quality_acceptance':False,'new_model_calls':0,'new_physics_steps':0,
            'original_motion_modified':False,'existing_episode_scores_modified':False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=audit(a.input)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:result[k] for k in ('id','velocity_status','failed_velocity_joint_count','drive_effort_status')}))


if __name__=='__main__':main()
