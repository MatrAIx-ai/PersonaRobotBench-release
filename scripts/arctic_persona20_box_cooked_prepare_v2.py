"""Prospective406 cooked-face middle/thumb native scene/control authoring.

Only a named shorter support, robot placement/reset and private motor targets
are authored. Raw source, object, native mechanics and acceptance stay fixed.
"""
import argparse
import copy
import json
from pathlib import Path
import shutil
import numpy as np
import arctic_persona_pilot as common
import arctic_g1_kinematics as ik
import arctic_g1_grasp_run as worker
import prepare_arctic_g1_box_grab as box
import prepare_arctic_g1_candidate as base
import author_arctic_g1_placement as placement
import author_arctic_g1_reset_pose as reset
import audit_arctic_g1_initial_collisions as collisions
from arctic_persona20_box_middle import middle_pair_fit


def prepare(geometry,fit_file,out):
    g=json.loads(geometry.read_text());f=json.loads(fit_file.read_text())
    common.require(g['number']==f['source']==406,'Exact406 required')
    for ref in f['inputs']:common.verify(ref)
    parent=common.verify(g['source_candidate']).parent
    model,spec=ik.load_candidate(parent);row=copy.deepcopy(f['results'][0])
    common.require(row['fit']['success'],'Pad fit not reached')
    out.mkdir(parents=True,exist_ok=False);shutil.copyfile(__file__,out/'author_snapshot.py')
    fixture=out/'support';support=box.author_support(parent,fixture,row['pair']['points'][0]);model,spec=ik.load_candidate(fixture)
    points=np.asarray(row['pair']['points']);normals=np.asarray(row['pair']['normals']);seed=row['fit']['hand_joint_targets_rad'];waypoints=[]
    for gap in (.001,.0001,-.0005):
        fit=middle_pair_fit(model,spec,row['features'],points+gap*normals,normals,seed=seed,max_nfev=450,position_tolerance_m=.0002,normal_tolerance_rad=.025)
        waypoints.append({'declared_pad_normal_gap_m':gap,'fit':fit});seed=fit['hand_joint_targets_rad']
        if not fit['success']:break
    proof={'source':406,'status':'CPU_PREPARATION','scope':'Prospective own406 authored mechanics only; no native success or persona claim',
        'selected_contact_link':'right_middle_elastomer','opposing_contact_link':'right_thumb_elastomer','object_part':'base',
        'inputs':[common.artifact(p) for p in (geometry,fit_file,Path(__file__),Path(box.__file__))],
        'support':support['box_base_edge_fixture'],'hand_waypoints':waypoints,
        'source_arrays_changed':False,'original_object_pose_hinge_geometry_and_native_limits_changed':False,
        'original_task_and_physical_thresholds_changed':False,'runtime_object_or_root_commands':0,'new_simulations':0,'model_calls':0,
        'incidental_contact_uncertainty':'The new cooked-face zero-gap CPU fit still has incidental middle distal backing/LID radius0.475mm and skin/LID0.249mm. Full approach/close input screening and new native all-pair force readback remain required; no LID force counts as BASE force.', 'controller_geometry_change':'Native cooked-polygon centroid/outward normal replaces approximate minY/−Y feature only; no old measured preload correction is inherited. The original author uses its declared1mm open/.1mm contact/−.5mm close geometry; prior3mm aperture failed native-bound finger IK (0.254mm/.0363rad residual), so only precontact aperture is reduced; the robot still begins at a separately collision-screened outside reset with unchanged native motor limits. Native force is unknown until own fresh controls.'}
    if len(waypoints)!=3 or not all(x['fit']['success'] for x in waypoints):
        proof['status']='CPU_NATIVE_OPEN_CLOSE_PAD_FIT_UNREACHED';common.write(out/'preparation.json',proof);print(proof['status']);return
    chosen,trials=box.search_placement(model,spec,waypoints,support['box_base_edge_fixture']['support']['high_m'][0]);proof['placement_trials']=trials
    if chosen is None:
        proof['status']='CPU_NATIVE_ARM_PATH_UNREACHED';common.write(out/'preparation.json',proof);print(proof['status']);return
    placed=out/'placed';placement.author(fixture,placed,neutral_wrist_position_m=chosen['neutral_wrist_position_m'],yaw_delta_degrees=chosen['yaw_degrees'])
    q={**waypoints[0]['fit']['hand_joint_targets_rad'],**chosen['ik'][0]['joint_targets_rad']}
    if 'left_shoulder_pitch_joint' in spec['initial_joint_positions_rad']:q['left_shoulder_pitch_joint']=-1.2
    candidate=out/'candidate';reset.author(placed,candidate,joint_targets_rad=q);audit=collisions.audit(candidate);common.write(out/'initial_collision_audit.json',audit)
    proof.update(candidate=str(candidate),candidate_spec=common.artifact(candidate/'g1_candidate.json'),initial_audit=common.artifact(out/'initial_collision_audit.json'))
    if audit['narrow_phase_positive_overlap_pairs'] or audit['boundary_touch_pairs'] or audit['ambiguous_pairs'] or audit['unsupported_enabled_colliders']:
        proof['status']='CPU_INITIAL_COLLISION_BLOCKED';common.write(out/'preparation.json',proof);print(proof['status']);return
    plan={'schema_version':'arctic.g1_joint_motor_plan/1','steps':[{'joint_targets_rad':{n:float(v) for n,v in {**x['joint_targets_rad'],**waypoints[i]['fit']['hand_joint_targets_rad']}.items()},'duration_s':(4.,3.,3.)[i]} for i,x in enumerate(chosen['ik'][1:])]}
    wrong={'schema_version':'arctic.g1_joint_motor_plan/1','steps':[{'joint_targets_rad':{n:float(v) for n,v in waypoints[-1]['fit']['hand_joint_targets_rad'].items()},'duration_s':3.}]}
    for name,p in [('positive',plan),('wrong_action',wrong)]:worker.validate_plan(p,base.preflight(candidate));common.write(out/f'{name}_motor_plan.json',p)
    proof.update(status='CPU_WAYPOINTS_READY_FULL_APPROACH_SCREEN_REQUIRED',plans={name:common.artifact(out/f'{name}_motor_plan.json') for name in ('positive','wrong_action')})
    common.write(out/'preparation.json',proof);print(proof['status'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--geometry',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();prepare(a.geometry.resolve(),a.fit.resolve(),a.out.resolve())
