"""Frozen sports object criteria plus measured mobile-G1 physical screens.

Authored semantic goals are distinct from source motion and persona validation.
Missing data cannot pass; unclosed independent audits prevent Physical PASS.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
try:from . import sports_object_scoring
except ImportError:import sports_object_scoring


def contract_for(number,config):
    config=json.loads(json.dumps(config,allow_nan=False))
    expected='bounce_ball' if number==607 else 'shoot_at_basket' if number in (605,606) else None
    if not expected or config.get('task_group')!=expected:raise ValueError('Sports goal differs from source action')
    if config.get('ball_radius_m')!=.105:raise ValueError('Standard ball required; adapted balls need a separate contract')
    if expected=='shoot_at_basket' and abs(config['hoop_center_m'][2]-3.05)>1e-9:raise ValueError('Standard 3.05m hoop required')
    instruction=('Bounce the ball at least three times, making each bounce rise at least 20 cm.' if number==607
        else 'Shoot the basketball through the 3.05 m basket, with the whole ball passing downward through the hoop after release from your hands.')
    return {'schema':'b07_mobile_g1_sports_contract.v1','clip_id':number,'instruction':instruction,'object_success':config,
        'contact_N':.05,'initial_hand_contact_N':.05,'initial_linear_speed_m_s':.08,'initial_angular_speed_rad_s':.8,
        'root_tilt_rad':.35,'root_drop_m':.10,'joint_tolerance_rad':.001,'loaded_penetration_m':.002,
        'source_motion_replay':False,'upstream_success_labels':False,
        'criteria_origin':'Existing authored sports_object_criteria_v1; no thresholds fitted to a trial outcome. Physical tolerances match the B07 G1 screens. Initial gate requires unsupported physical held-ball stability, not task success.',
        'persona_origin':'Source identity and admissible independent records only; no preference or behavior-consistency success inferred.'}


def score_trace(x,*,start_index,limits,provenance,contract):
    t=np.asarray(x['time_s'],float)[start_index:]
    if len(t)<3 or not np.isfinite(t).all() or (np.diff(t)<=0).any() or np.diff(t).max()>1/240+1e-7:
        raise ValueError('Continuous actual physics telemetry at least240Hz required')
    read=lambda k:np.asarray(x[k])[start_index:]
    required={'object_position_m':(len(t),1,3),'object_quaternion_wxyz':(len(t),1,4),'object_velocity':(len(t),1,6),
        'hand_force_N':(len(t),1,2),'object_floor_force_N':(len(t),1),'object_support_force_N':(len(t),1)}
    for key,shape in required.items():
        if read(key).shape!=shape or not np.isfinite(read(key)).all():raise ValueError('Missing/invalid actual sports measurement: '+key)
    if not 0<=start_index<len(x['time_s']):raise ValueError('Invalid accepted-task start')
    task_trace={'time':t,'names':np.array(['basketball']),'position':read('object_position_m'),'quaternion_wxyz':read('object_quaternion_wxyz'),
        'linear_velocity':read('object_velocity')[:,:,:3],'angular_velocity':read('object_velocity')[:,:,3:],
        'hand_force':read('hand_force_N'),'grip_force':read('hand_force_N'),
        'floor_force':read('object_floor_force_N'),'support_force':read('object_support_force_N')}
    task=sports_object_scoring.score(task_trace,contract['object_success'])
    # Screen every recorded step, including initialization. These are measured
    # configuration limits, not isolated drive-effort measurements.
    q=np.asarray(x['joint_position_rad']);v=np.asarray(x['joint_velocity_rad_s']);all_t=np.asarray(x['time_s'])
    caps=np.asarray(provenance['joint_max_velocities_rad_s']);limits=np.asarray(limits)
    if q.shape!=v.shape or q.shape!=(len(all_t),len(caps)) or limits.shape!=(len(caps),2):raise ValueError('Incomplete joint measurements')
    for key,value in x.items():
        value=np.asarray(value)
        if value.dtype.kind in 'fi' and not np.isfinite(value).all():raise ValueError('Nonfinite measured state: '+key)
    tilt=np.arccos(np.clip(Rotation.from_quat(np.asarray(x['root_quaternion_wxyz'])[:,[1,2,3,0]]).apply([0,0,1])[:,2],-1,1))
    if not np.isfinite(caps).all() or (caps<=0).any() or not np.isfinite(limits).all() or (limits[:,0]>=limits[:,1]).any():
        raise ValueError('Invalid runtime actuator limits')
    joint_error=float(np.maximum(0,np.maximum(limits[:,0]-q,q-limits[:,1])).max());speed_excess=float(np.maximum(0,abs(v)-caps).max())
    depth=float(max(np.asarray(x['loaded_robot_environment_penetration_m']).max(),np.asarray(x['loaded_object_environment_penetration_m']).max()))
    physical={'finite_continuous_measurement':True,'mobile_root_upright':bool(tilt.max()<contract['root_tilt_rad'] and np.asarray(x['root_position_m'])[:,2].min()>np.asarray(x['root_position_m'])[0,2]-contract['root_drop_m']),
        'joint_limits':joint_error<=contract['joint_tolerance_rad'],'measured_joint_speed_caps':speed_excess<=1e-6,
        'loaded_contact_depth':depth<=contract['loaded_penetration_m'],'no_nonfoot_floor_contact':float(np.asarray(x['nonfoot_floor_force_N']).max())<contract['contact_N'],
        'all_colliders_enabled':provenance['collision_disabled_count']==0,
        'no_attachments_or_runtime_state_commands':all(provenance[k]==0 for k in ('runtime_object_pose_commands','runtime_root_pose_commands','external_object_forces','hand_object_constraints'))}
    return {'task_success':task['success'],'task_status':task['task_outcome'],'task_checks':task.get('checks',{}),'object_task_score':task,
        'physical_checks':physical,'physical_quality':'FAIL' if not all(physical.values()) else 'NOT_EVALUATED',
        'physical_quality_missing':['Independent whole-body geometry audit','Matched positive and negative physical controls','Isolated drive-effort measurement'],
        'persona_status':'UNVERIFIED','persona_success':None,'metrics':{'maximum_joint_limit_violation_rad':joint_error,
            'maximum_joint_velocity_excess_rad_s':speed_excess,'maximum_loaded_penetration_m':depth,'maximum_root_tilt_rad':float(tilt.max())},
        'source_replay':False,'original_motion_modified':False,'complete_workflow_acceptance':False}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--measurement-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.measurement_dir;metadata=json.loads((root/'episode.json').read_text())
    import hashlib
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if sha(root/'measured_state.npz')!=metadata['trace_sha256'] or sha(root/'asset_scene.usdc')!=metadata['asset_scene_sha256']:raise ValueError('Unbound measured episode')
    contract=json.loads((root/'frozen_contract.json').read_text())
    contract_sha=hashlib.sha256(json.dumps(contract,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest()
    if contract_sha!=metadata['contract_sha256'] or contract['clip_id']!=metadata['id']:raise ValueError('Frozen task contract binding differs')
    z=np.load(root/'measured_state.npz',allow_pickle=False)
    if z['joint_names'].tolist()!=metadata['joint_names']:raise ValueError('Measured joint order differs')
    result=score_trace(dict(z),start_index=metadata['start_index'],limits=metadata['joint_limits_rad'],provenance=metadata['provenance'],contract=contract)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({'task':result['task_status'],'physical_quality':result['physical_quality']}))


if __name__=='__main__':main()
