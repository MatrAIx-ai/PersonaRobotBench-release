#!/usr/bin/env python3
"""CPU authoring of exact456 auxiliary native grasp controls using arm IK.

Only authored robot reset and motor targets change. Original object/support,
native joint limits/materials, source arrays and task/physical criteria stay fixed.
The425 measured control is an engineering prior, never456 qualification.
"""
import argparse
import os
import copy
import gzip
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom

ROOT=Path(__file__).resolve().parents[1]
FROZEN=Path('/home/haichao/code/PersonaRobotBench-arctic456-immutable-producer-20261114')
STAGING=Path('/home/haichao/code/persona_pilot_staging/validation_runs')
os.environ['PRB_ARCTIC_REGISTRY_SOURCE456']='1'
sys.path.insert(0,str(FROZEN/'scripts'))
from arctic_g1_kinematics import load_candidate,pose_matrix,matrix_pose,RIGHT_ARM
from prepare_arctic_g1_candidate import preflight,artifact,validate_action
import author_arctic_g1_reset_pose as reset
import author_arctic_g1_placement as placement
import audit_arctic_g1_initial_collisions as collisions


def read(p):return json.loads(Path(p).read_text())
def save(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def baseline(episode):
    report=read(episode/'verification.json');trace=episode/'trace.jsonl.gz'
    assert artifact(trace)['sha256']==report['trace_sha256'] and report['model_calls']==0
    with gzip.open(trace,'rt') as stream:
        for line in stream:
            row=json.loads(line)
            if row['t']>=1.-1e-6:
                assert row['contact_measurements_valid'] and not any(row['object_sleep_states'].values());return row
    raise ValueError('Missing own measured baseline')
def body(row,path):
    v=row['bodies'][path];return pose_matrix(v['position_m'],v['quaternion_wxyz'])
def properties(prim):
    return {'type':prim.GetTypeName(),'attributes':{a.GetName():(str(a.GetTypeName()),repr(a.Get())) for a in prim.GetAttributes()},
            'relationships':{r.GetName():list(map(str,r.GetTargets())) for r in prim.GetRelationships()}}
def nonrobot(stage):return {str(p.GetPath()):properties(p) for p in stage.Traverse() if not str(p.GetPath()).startswith('/World/Robot')}


def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    own=STAGING/'arctic_persona20_20261114/source456_initial01'
    reference=STAGING/'arctic_persona20_20261114/source425_controls01/candidate'
    oldjob=read(STAGING/'arctic_controls_portable425_20261113_run01/positive_job/job.json')
    oldepisode=STAGING/'arctic_controls_portable425_20261113_run01/native_controls_run01/positive_episode'
    ownepisode=STAGING/'arctic_persona20_20261114/source456_passive02/no_action_episode'
    oldmodel,old=load_candidate(reference);ownspec=preflight(own)
    assert old['number']==425 and ownspec['number']==456
    assert ownspec['source']['source_sample']['sample_id']=='s01/capsulemachine_grab_01'
    assert read(oldepisode/'verification.json')['physical_quality']['status']=='PASS'
    a,b=baseline(oldepisode),baseline(ownepisode);delta=body(b,old['object_bodies'][0])@np.linalg.inv(body(a,old['object_bodies'][0]))
    angles=Rotation.from_matrix(delta[:3,:3]).as_euler('xyz',degrees=True)
    oldplan=read(oldjob['motor_plan_file']['path']);assert artifact(oldjob['motor_plan_file']['path'])==oldjob['motor_plan_file']
    reset.author(own,out/'reference_reset',joint_targets_rad=old['initial_joint_positions_rad'])
    wrist=old['hand_mounts']['right']['wrist_body'];oldpose=oldmodel.forward(old['initial_joint_positions_rad'],wrist);desired=delta@oldpose
    placement.author(out/'reference_reset',out/'yaw_placement',neutral_wrist_position_m=desired[:3,3].tolist(),yaw_delta_degrees=float(angles[2]))
    model,spec=load_candidate(out/'yaw_placement')
    pose=matrix_pose(desired)
    fit=model.solve(spec['initial_joint_positions_rad'],pose['position_m'],pose['orientation_wxyz'],body=wrist,
                    position_tolerance_m=1e-6,orientation_tolerance_rad=1e-5,restarts=1,max_nfev=500)
    assert fit['success'],'Own native reset orientation not reachable'
    reset_fit=copy.deepcopy(fit)
    reset.author(out/'yaw_placement',out/'candidate',joint_targets_rad=fit['joint_targets_rad'])
    model,spec=load_candidate(out/'candidate');current=dict(spec['initial_joint_positions_rad']);prior=dict(old['initial_joint_positions_rad'])
    plan=copy.deepcopy(oldplan);proof=[]
    for i,action in enumerate(plan['steps']):
        prior,_=validate_action(oldplan['steps'][i],old['joints'],prior)
        target=delta@oldmodel.forward(prior,wrist);pose=matrix_pose(target)
        seed=dict(current);seed.update(oldplan['steps'][i]['joint_targets_rad'])
        fit=model.solve(seed,pose['position_m'],pose['orientation_wxyz'],body=wrist,
                        position_tolerance_m=1e-6,orientation_tolerance_rad=1e-5,restarts=1,max_nfev=500)
        assert fit['success'],f'Own456 native waypoint{i} not reachable'
        action['joint_targets_rad'].update(fit['joint_targets_rad'])
        current,_=validate_action(action,spec['joints'],current)
        proof.append({'step':i,'position_error_m':fit['position_error_m'],'orientation_error_rad':fit['orientation_error_rad'],
                      'maximum_arm_correction_rad':max(abs(current[n]-prior[n]) for n in RIGHT_ARM),'solver_evaluations':fit['solver_evaluations']})
    initial=collisions.audit(out/'candidate');save(out/'initial_collision_audit.json',initial)
    original_stage=Usd.Stage.Open(str(own/'initial.usda'));new_stage=Usd.Stage.Open(str(out/'candidate/initial.usda'))
    assert nonrobot(original_stage)==nonrobot(new_stage),'Original object/support/physics changed'
    save(out/'positive_motor_plan.json',plan)
    save(out/'cpu_transfer.json',{'status':'CPU_EXACT456_ARM_COMPENSATION_REQUIRES_PATH_AND_NATIVE_CONTROLS','source':456,
        'source_id':'s01/capsulemachine_grab_01','author':artifact(__file__),'candidate':artifact(out/'candidate/g1_candidate.json'),
        'parent_candidate':artifact(own/'g1_candidate.json'),'reference_candidate':artifact(reference/'g1_candidate.json'),
        'reference_positive':artifact(oldepisode/'verification.json'),'own_passive':artifact(ownepisode/'verification.json'),
        'reference_trace':artifact(oldepisode/'trace.jsonl.gz'),'own_passive_trace':artifact(ownepisode/'trace.jsonl.gz'),
        'object_to_object_transform':delta.tolist(),'euler_xyz_degrees':angles.tolist(),'reset_ik':reset_fit,'waypoint_ik':proof,
        'plan':artifact(out/'positive_motor_plan.json'),'initial_collision_audit':artifact(out/'initial_collision_audit.json'),
        'all_composed_nonrobot_prims_identical':True,'new_native_models':0,'native_qualification_inherited':False,
        'source_arrays_changed':False,'task_or_physical_thresholds_changed':False,'runtime_object_or_root_commands':0,
        'scope':'Prospective private authored robot control, preserving own original grab source. Measured pose discrepancy is solved by native arm joints, not ignored or clamped. Auxiliary authored control only; never original human motion or model action.'})
    assert initial['status']=='NO_POSITIVE_VOLUME_ROBOT_SCENE_INPUT_OVERLAP'
    print(json.dumps({'status':'CPU456_EXACT_ARM_TARGETS_FOUND','maximum_arm_correction_rad':max(x['maximum_arm_correction_rad'] for x in proof),'candidate':str(out/'candidate')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();prepare(a.out.resolve())
