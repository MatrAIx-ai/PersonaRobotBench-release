"""CPU native-collider diagnostics at prospective box-grasp joint targets.

Object geometry is transformed to a hash-bound observed passive baseline for
analysis only. No scene/source state is rewritten, and no planned target is
claimed to be an achieved physical state. Full swept paths and self-collisions
remain outside this diagnostic.
"""
from __future__ import annotations
import argparse
import copy
import itertools
import json
from pathlib import Path
import numpy as np
import audit_arctic_g1_initial_collisions as audit
import arctic_g1_kinematics as ik
import prepare_arctic_g1_candidate as base
import prepare_arctic_g1_box_grab as box


def transformed(row, change):
    change=np.asarray(change,float)
    if change.shape!=(4,4) or not np.isfinite(change).all() or not np.allclose(change[:3,:3].T@change[:3,:3],np.eye(3),atol=1e-8):
        raise ValueError('Finite rigid body transforms required')
    result=copy.copy(row)
    for key in ('inner','outer'):
        equations=np.asarray(row[key]);normal=equations[:,:3]@change[:3,:3].T
        result[key]=np.c_[normal,equations[:,3]-normal@change[:3,3]]
    corners=np.asarray(list(itertools.product(*zip(row['low'],row['high']))))
    corners=corners@change[:3,:3].T+change[:3,3]
    result['low'],result['high']=corners.min(0),corners.max(0)
    return result


def compare(robot, scene):
    rows=[]
    for a,b in itertools.product(robot,scene):
        if np.any(np.minimum(a['high'],b['high'])-np.maximum(a['low'],b['low']) < -1e-8):continue
        inner=audit.convex_intersection_radius(a['inner'],b['inner']);outer=audit.convex_intersection_radius(a['outer'],b['outer'])
        result='CERTIFIED_OVERLAP' if inner>1e-7 else 'CERTIFIED_SEPARATED' if outer< -1e-7 else 'TOUCH_OR_UNRESOLVED'
        rows.append({'robot_collider':a['path'],'robot_owner':a['owner'],'scene_collider':b['path'],'scene_owner':b['owner'],
            'scene_role':b['role'],'result':result,'inner_radius_m':inner,'outer_radius_m':outer})
    return {'tested_robot_scene_pairs':len(robot)*len(scene),'robot_colliders':len(robot),'scene_colliders':len(scene),
        'certified_overlaps':[r for r in rows if r['result']=='CERTIFIED_OVERLAP'],
        'touch_or_unresolved':[r for r in rows if r['result']=='TOUCH_OR_UNRESOLVED'],'narrow_phase_pairs':rows}


def analyze(author_directory, output):
    from pxr import Usd,UsdGeom
    folder=Path(author_directory).resolve(strict=True);summary=json.loads((folder/'engineering_transfer.json').read_text())
    geometry=json.loads((folder/'native_geometry_search.json').read_text());candidate=Path(summary['candidate']);spec,colliders,disabled,unsupported,settings=audit.inventory(candidate)
    if unsupported:raise ValueError('All native enabled collider types must be supported')
    original_candidate=Path(geometry['source_candidate']['path']).parent
    original=base.preflight(original_candidate);measured=box.validate_binding(geometry,original_candidate,original)
    model,_=ik.load_candidate(candidate);old=model.poses(spec['initial_joint_positions_rad'])
    stage=Usd.Stage.Open(str(candidate/spec['scene']));cache=UsdGeom.XformCache();scene=[]
    for row in colliders:
        if row['role']=='table':scene.append(row)
        elif row['role']=='object':
            baseline=ik.pose_matrix(measured[row['owner']]['position_m'],measured[row['owner']]['orientation_wxyz'])
            authored=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(row['owner'])),float).T
            scene.append(transformed(row,baseline@np.linalg.inv(authored)))
    q=dict(spec['initial_joint_positions_rad']);states=[('authored_reset_against_estimated_settled_object',q.copy())]
    plan=json.loads((folder/'positive_motor_plan.json').read_text())
    for i,step in enumerate(plan['steps']):q.update(step['joint_targets_rad']);states.append(('motor_target_'+str(i+1),q.copy()))
    reports=[]
    for name,q in states:
        desired=model.poses(q);robot=[transformed(row,desired[row['owner']]@np.linalg.inv(old[row['owner']])) for row in colliders if row['role']=='robot']
        report=compare(robot,scene);report['name']=name;reports.append(report)
    result={'schema_version':'arctic.native_box_grasp_waypoint_geometry/1','number':spec['number'],'candidate_spec':base.artifact(candidate/'g1_candidate.json'),
        'scene':base.artifact(candidate/spec['scene']),'motor_plan':base.artifact(folder/'positive_motor_plan.json'),
        'geometry_evidence':base.artifact(folder/'native_geometry_search.json'),'author_source':base.artifact(__file__),
        'complete_auditor_source':base.artifact(audit.__file__),'object_baseline_scope':geometry['scope'],'waypoints':reports,
        'all_enabled_colliders':len(colliders),'unsupported_enabled_geometry':unsupported,'disabled_colliders':disabled,
        'physical_states':'NOT_MEASURED','task_outcome':'NOT_EVALUATED','new_simulations':0,'new_model_calls':0,
        'scope':'All native robot-vs-object/table target-pose input hulls. Scored BASE and incidental TOP contacts at closing drive targets are diagnostic predictions; actual contact forces, motor deflection and grasp outcomes require physics. No swept-path, self-collision or cooked-hull guarantee.'}
    base.save(output,result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--author',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    r=analyze(a.author,a.out);print(json.dumps({'number':r['number'],'overlap_counts':[len(w['certified_overlaps']) for w in r['waypoints']]}))
if __name__=='__main__':main()
