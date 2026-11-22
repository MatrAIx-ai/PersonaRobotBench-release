"""Author a prospective native box BASE-edge motor grasp, using CPU geometry.

A named shorter static support exposes the unchanged BASE underside. Reset
and approach remain collision clear. Closing targets are engineering motor
commands whose actual contacts and original grasp outcome require simulation.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation

import prepare_arctic_g1_candidate as base
import arctic_g1_kinematics as ik
import arctic_native_pad_fit as pads

VERSION = "arctic.g1_box_base_edge_grasp_author/1"
NUMBERS = (406, 426, 440)


def support_from_feature(low, high, combined_com, feature, *, overhang_m=.04):
    low, high = np.asarray(low, float).copy(), np.asarray(high, float).copy()
    com, feature = np.asarray(combined_com, float), np.asarray(feature, float)
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (low,high,com,feature)) or np.any(high <= low):
        raise ValueError("Require finite source support, mass-weighted COM and real BASE feature")
    if not .025 <= overhang_m <= .06: raise ValueError("Bound the prospective support-edge exposure")
    original_height = float(high[2]); high[0] = float(feature[0] - overhang_m)
    margins = np.r_[com[:2] - low[:2], high[:2] - com[:2]]
    if np.any(high <= low) or margins.min() < .03:
        raise ValueError("The original object COM must remain at least30mm inside the shortened support")
    return {"low_m":low.tolist(), "high_m":high.tolist(), "center_m":((low+high)/2).tolist(),
        "dimensions_m":(high-low).tolist(), "edge_axis":"X", "edge_sign":1,
        "edge_exposure_from_feature_m":overhang_m, "source_combined_com_world_m":com.tolist(),
        "source_com_support_margins_m":margins.tolist(), "minimum_com_margin_m":float(margins.min()),
        "table_top_height_unchanged_m":original_height, "runtime_support_commands":False}


def inspect(candidate):
    from pxr import Usd, UsdGeom, UsdPhysics
    folder=Path(candidate).resolve(strict=True); spec=base.preflight(folder)
    checker=json.loads(Path(spec['original_checker']['path']).read_text())
    if spec['number'] not in NUMBERS or spec['source']['native_binding']['object_family'] != 'box':
        raise ValueError('Require an exact assigned native box-grasp clip')
    if checker['task_rules']['require_lift'] is not False or set(checker['target_rules']) != {'_unassigned'}:
        raise ValueError('Require unchanged original unassigned, table-supported stable-grasp criteria')
    stage=Usd.Stage.Open(str(folder/spec['scene'])); cache=UsdGeom.XformCache(); poses={}; masses=[]
    for name in spec['object_bodies']:
        prim=stage.GetPrimAtPath(name);t=np.asarray(cache.GetLocalToWorldTransform(prim),float).T
        poses[name]=t.tolist();a=UsdPhysics.MassAPI(prim);mass=float(a.GetMassAttr().Get());com=np.asarray(a.GetCenterOfMassAttr().Get(),float)
        if not math.isfinite(mass) or mass<=0 or not np.isfinite(com).all():raise ValueError('Native mass/COM missing')
        masses.append((mass,t[:3,:3]@com+t[:3,3]))
    table=UsdGeom.Cube(stage.GetPrimAtPath(spec['support_body']))
    if not table or UsdPhysics.RigidBodyAPI(table.GetPrim()).GetKinematicEnabledAttr().Get() is not True:
        raise ValueError('Require the authored static native support cube')
    m=np.asarray(cache.GetLocalToWorldTransform(table.GetPrim()),float).T
    if np.max(abs(m[:3,:3]-np.diag(np.diag(m[:3,:3]))))>1e-8:raise ValueError('Support must be axis aligned')
    corners=np.array([[x,y,z] for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)])*table.GetSizeAttr().Get()
    corners=corners@m[:3,:3].T+m[:3,3]
    return spec, {'object_world_transforms':poses,'combined_com_m':(sum(a*b for a,b in masses)/sum(a for a,_ in masses)).tolist(),
        'table_low_m':corners.min(0).tolist(),'table_high_m':corners.max(0).tolist()}


def author_support(parent, output, feature):
    from pxr import Gf, Usd, UsdGeom, UsdUtils
    parent=Path(parent).resolve(strict=True); original,source=inspect(parent);output=Path(output).absolute()
    support=support_from_feature(source['table_low_m'],source['table_high_m'],source['combined_com_m'],feature)
    output.mkdir(parents=True,exist_ok=False);shutil.copyfile(parent/original['scene'],output/original['scene'])
    shutil.copyfile(original['generator_snapshot']['path'],output/'generator_snapshot.py')
    shutil.copyfile(__file__,output/'box_grab_author_snapshot.py')
    shutil.copyfile(pads.__file__,output/'native_pad_fit_snapshot.py')
    stage=Usd.Stage.Open(str(output/original['scene']));cube=UsdGeom.Cube(stage.GetPrimAtPath(original['support_body']))
    m=np.eye(4);m[:3,:3]=np.diag(support['dimensions_m'])/float(cube.GetSizeAttr().Get());m[:3,3]=support['center_m']
    UsdGeom.Xformable(cube.GetPrim()).MakeMatrixXform().Set(Gf.Matrix4d(m.T.tolist()));stage.GetRootLayer().Save()
    cache=UsdGeom.XformCache()
    for name,expected in source['object_world_transforms'].items():
        if not np.array_equal(np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(name)),float).T,expected):
            raise ValueError('Authoring support changed the original source object transform')
    layers,assets,unresolved=UsdUtils.ComputeAllDependencies(str(output/original['scene']))
    deps={str(Path(l.realPath).resolve()) for l in layers if l.realPath}|{str(Path(p).resolve()) for p in assets};deps.discard(str(output/original['scene']))
    if unresolved or deps!={r['path'] for r in original['asset_dependencies']}:raise ValueError('Native asset dependency set changed')
    spec=copy.deepcopy(original);spec['scene_sha256']=base.digest(output/spec['scene']);spec['generator_snapshot']=base.artifact(output/'generator_snapshot.py')
    spec['preparation_sources'] += [base.artifact(parent/'g1_candidate.json'),base.artifact(parent/original['scene']),base.artifact(output/'box_grab_author_snapshot.py'),base.artifact(output/'native_pad_fit_snapshot.py')]
    spec['box_base_edge_fixture']={'schema_version':VERSION,'support':support,'parent_candidate':base.artifact(parent/'g1_candidate.json'),
        'source_object_world_transforms':source['object_world_transforms'],'source_object_pose_hinge_meshes_mass_com_limits_unchanged':True,
        'source_arrays_changed':False,'original_checker_thresholds_changed':False,'fresh_physical_controls_required':True,'task_outcome':'NOT_EVALUATED'}
    base.save(output/'g1_candidate.json',spec);base.preflight(output);return spec


def validate_binding(data, parent, spec):
    if data.get('schema_version') != 'arctic.native_box_base_edge_geometry/1' or data.get('number') != spec['number'] or data.get('source_sha256') != spec['source']['source_sha256']:
        raise ValueError('Geometry belongs to another exact source clip')
    for key in ('source_candidate','source_scene','measured_raw_trace','search_evidence'):
        row=data[key]
        if base.digest(row['path']) != row['sha256']:raise ValueError('Frozen native geometry input changed: '+key)
    if Path(data['source_candidate']['path']).resolve() != (Path(parent)/'g1_candidate.json').resolve():raise ValueError('Different original candidate binding')
    target=None
    with Path(data['measured_raw_trace']['path']).open() as stream:
        for line in stream:
            row=json.loads(line)
            if abs(row['time_s']-data['measured_t'])<1e-9:target=row;break
    if target is None:raise ValueError('Measured bootstrap row absent')
    measured={n:{'position_m':p,'orientation_wxyz':q} for n,p,q in zip(target['body_paths'],target['body_positions_m'],target['body_quaternions_wxyz']) if n in spec['object_bodies']}
    if measured != data['measured_body_poses'] or set(measured)!=set(spec['object_bodies']):raise ValueError('Measured source body poses changed')
    return measured


def validate_feature(record, model, spec, measured):
    from pxr import Usd
    import arctic_grasp_physx as native
    features=record['features'];pair=record['pair']
    if [r['link'] for r in features] != ['right_index_elastomer','right_thumb_elastomer']:
        raise ValueError('Freeze the prospective native selected/opposing pad pair')
    points,normals=np.asarray(pair['points'],float),np.asarray(pair['normals'],float)
    if points.shape!=(2,3) or normals.shape!=(2,3) or not np.isfinite(points).all() or not np.isfinite(normals).all():raise ValueError('Bad BASE features')
    if abs(np.linalg.norm(normals,axis=1)-1).max()>1e-6 or normals[0]@normals[1]>-.5:raise ValueError('BASE normals must meet original opposition threshold')
    stage=Usd.Stage.Open(str(Path(spec['_candidate_folder'])/spec['scene']))
    from scipy.spatial import ConvexHull
    object_geometry=native.owned_collision_vertices(stage,stage.GetPrimAtPath('/World/Object'),spec['object_bodies'])
    bottom=spec['object_bodies'][0]
    if not bottom.endswith('/bottom'):raise ValueError('Unexpected native box BASE path')
    m=ik.pose_matrix(measured[bottom]['position_m'],measured[bottom]['orientation_wxyz']);v=np.asarray(object_geometry[bottom])@m[:3,:3].T+m[:3,3]
    hull=ConvexHull(v)
    for point,normal in zip(points,normals):
        distances=hull.equations[:,:3]@point+hull.equations[:,3]
        aligned=hull.equations[:,:3]@normal>.999
        if distances.max()>.00005 or not np.any(aligned & (abs(distances)<.00005)):raise ValueError('Declared feature is not on its actual native BASE facet')
    geometry=native.owned_collision_vertices(stage,stage.GetPrimAtPath('/World/Robot/RightHand'),spec['hand_links']['right'].values())
    for feature in features:
        if feature['body'] != spec['hand_links']['right'][feature['link']]:raise ValueError('Feature binds another native hand')
        vertices=np.asarray(geometry[feature['body']]);normal=np.asarray(feature['outward_normal_body'],float);point=np.asarray(feature['point_body_m'],float)
        if abs(np.linalg.norm(normal)-1)>1e-6 or abs(float(point@normal-(vertices@normal).max()))>.00025:
            raise ValueError('Feature is not an actual native skin support patch')
    return points,normals


def fit_waypoints(model,spec,record):
    points,normals=np.asarray(record['pair']['points']),np.asarray(record['pair']['normals'])
    result=[];seed=record['fit']['hand_joint_targets_rad']
    for gap in (.003,.0001,-.0005):
        fit=pads.fit_native_pad_pair(model,spec,record['features'],points+gap*normals,normals,seed=seed,
            position_tolerance_m=.0002,normal_tolerance_rad=.025,max_nfev=300)
        result.append({'declared_pad_normal_gap_m':gap,'fit':fit});seed=fit['hand_joint_targets_rad']
        if not fit['success']:return result
    return result


def search_placement(model,spec,waypoints,table_high_x,*,maximum_placements=48):
    q0=dict(spec['initial_joint_positions_rad']);targets=[ik.pose_matrix(r['fit']['palm_pose']['position_m'],r['fit']['palm_pose']['orientation_wxyz']) for r in waypoints]
    # Clear reset comes from real geometry outside the source and shortened support.
    reset_target=targets[0].copy();reset_target[:3,3]+=np.array([.10,0.,.12]);targets.insert(0,reset_target)
    old_axis=np.asarray(model.reach_bound(q0,targets[0][:3,3])['axis_origin_m']);old_wrist=model.forward(q0,spec['hand_mounts']['right']['wrist_body'])[:3,3]
    center=np.mean([t[:3,3] for t in targets],axis=0);trials=[]
    for yaw in (180.,135.,225.,90.,270.,0.):
        r=Rotation.from_euler('z',yaw,degrees=True).as_matrix()
        for dx in (.28,.34):
            for dz in (.18,.28,.08,.38):
                if len(trials)>=maximum_placements:return None,trials
                shoulder=np.array([max(table_high_x+.28,center[0]+dx),center[1],center[2]+dz]);change=np.eye(4);change[:3,:3]=r;change[:3,3]=shoulder-r@old_axis
                current_model=copy.copy(model);current_model.world_from_base=change@model.world_from_base
                q=dict(q0)
                if 'left_shoulder_pitch_joint' in q:q['left_shoulder_pitch_joint']=-1.2
                solutions=[]
                for target in targets:
                    p=ik.matrix_pose(target);fit=current_model.solve(q,p['position_m'],p['orientation_wxyz'],max_nfev=300,restarts=3);solutions.append(fit)
                    if not fit['success']:break
                    q.update(fit['joint_targets_rad'])
                trial={'yaw_degrees':yaw,'shoulder_position_m':shoulder.tolist(),'world_change':change.tolist(),'ik':solutions};trials.append(trial)
                if len(solutions)==len(targets) and all(a['success'] for a in solutions):
                    trial['neutral_wrist_position_m']=(change[:3,:3]@old_wrist+change[:3,3]).tolist();return trial,trials
    return None,trials


def prepare(parent, output, geometry_file, *, result_index=-1):
    import author_arctic_g1_placement as placement
    import author_arctic_g1_reset_pose as reset
    import audit_arctic_g1_initial_collisions as collision
    import arctic_g1_grasp_run as worker
    parent=Path(parent).resolve(strict=True);output=Path(output).absolute();model,original=ik.load_candidate(parent);inspect(parent)
    data=json.loads(Path(geometry_file).read_text());record=data['results'][result_index]
    measured=validate_binding(data,parent,original)
    validate_feature(record,model,{**original,'_candidate_folder':str(parent)},measured)
    output.mkdir(parents=True,exist_ok=False);shutil.copyfile(__file__,output/'box_grab_author_snapshot.py');shutil.copyfile(geometry_file,output/'native_geometry_search.json')
    fixture=output/'support';support=author_support(parent,fixture,record['pair']['points'][0]);model,spec=ik.load_candidate(fixture)
    fingers=fit_waypoints(model,spec,record)
    summary={'schema_version':VERSION,'number':original['number'],'author':base.artifact(output/'box_grab_author_snapshot.py'),
        'geometry_evidence':base.artifact(output/'native_geometry_search.json'),'geometry_entry_index':result_index,'source':original['source'],'bootstrap_input_binding':{k:data[k] for k in ('source_candidate','source_scene','measured_raw_trace','search_evidence','measured_t','measured_body_poses')},
        'original_checker':original['original_checker'],'support':support['box_base_edge_fixture'],'hand_waypoints':fingers,
        'selected_contact_link':'right_index_elastomer','opposing_contact_link':'right_thumb_elastomer','grasp_object_part':'base',
        'baseline_scope':data.get('scope','Prospective geometry; matched-reset settling remains to be measured'),
        'task_outcome':'NOT_EVALUATED','physical_controls':'UNEXECUTED','new_model_calls':0,'new_simulations':0,
        'private_motor_plans_are_policy_inputs':False,'original_checker_thresholds_changed':False,'source_arrays_changed':False}
    if not all(r['fit']['success'] for r in fingers):
        summary['status']='NATIVE_FINGER_FIT_UNREACHED';base.save(output/'engineering_transfer.json',summary);return summary
    chosen,trials=search_placement(model,spec,fingers,support['box_base_edge_fixture']['support']['high_m'][0]);summary['placement_trials']=trials
    if chosen is None:
        summary['status']='NATIVE_ARM_IK_UNREACHED';base.save(output/'engineering_transfer.json',summary);return summary
    placed=output/'placed';placement.author(fixture,placed,neutral_wrist_position_m=chosen['neutral_wrist_position_m'],yaw_delta_degrees=chosen['yaw_degrees'])
    q={**fingers[0]['fit']['hand_joint_targets_rad'],**chosen['ik'][0]['joint_targets_rad']}
    if 'left_shoulder_pitch_joint' in spec['initial_joint_positions_rad']:q['left_shoulder_pitch_joint']=-1.2
    candidate=output/'candidate';reset.author(placed,candidate,joint_targets_rad=q);audit=collision.audit(candidate);base.save(output/'complete_initial_collision_audit.json',audit)
    summary.update(candidate=str(candidate),candidate_spec=base.artifact(candidate/'g1_candidate.json'),complete_initial_collision_audit=base.artifact(output/'complete_initial_collision_audit.json'))
    if audit['narrow_phase_positive_overlap_pairs'] or audit['ambiguous_pairs'] or audit['unsupported_enabled_colliders'] or audit['boundary_touch_pairs']:
        summary['status']='COMPLETE_INITIAL_COLLISION_GATE_BLOCKED';base.save(output/'engineering_transfer.json',summary);return summary
    steps=[]
    for i,solution in enumerate(chosen['ik'][1:]):
        steps.append({'joint_targets_rad':{n:float(v) for n,v in {**solution['joint_targets_rad'],**fingers[i]['fit']['hand_joint_targets_rad']}.items()},'duration_s':(4.,3.,3.)[i]})
    positive={'schema_version':'arctic.g1_joint_motor_plan/1','steps':steps};worker.validate_plan(positive,base.preflight(candidate));base.save(output/'positive_motor_plan.json',positive)
    # A genuinely wrong hypothesis closes the scored fingers at the clear reset, never approaches the object.
    wrong={'schema_version':'arctic.g1_joint_motor_plan/1','steps':[{'joint_targets_rad':{n:float(v) for n,v in fingers[-1]['fit']['hand_joint_targets_rad'].items()},'duration_s':3.}]};worker.validate_plan(wrong,base.preflight(candidate));base.save(output/'wrong_action_motor_plan.json',wrong)
    summary.update(status='CPU_AUTHORED_PROSPECTIVE_MOTOR_GRASP_REQUIRES_FRESH_CONTROLS',evaluator_only_plans={n:base.artifact(output/(n+'_motor_plan.json')) for n in ('positive','wrong_action')},
        contact_interpretation='Motor closure may create incidental TOP contacts. Only actual measured BASE selected/opposing forces and unchanged original+quality checkers determine acceptance.')
    base.save(output/'engineering_transfer.json',summary);return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--geometry',type=Path,required=True);p.add_argument('--result-index',type=int,default=-1);a=p.parse_args()
    r=prepare(a.parent,a.out,a.geometry,result_index=a.result_index);print(json.dumps({'number':r['number'],'status':r['status'],'out':str(a.out)}))
if __name__=='__main__':main()
