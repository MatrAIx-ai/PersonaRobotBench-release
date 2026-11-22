"""Read-only free-palm whole-hand collision screen for source406 fit."""
import argparse
import copy
import itertools
import json
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom
import arctic_persona_pilot as common
import arctic_g1_kinematics as ik
import audit_arctic_g1_initial_collisions as audit
import prepare_arctic_g1_box_grab as box


def moved(row,t):
    row=copy.deepcopy(row);r=t[:3,:3];p=t[:3,3]
    for key in ('inner','outer'):
        n=row[key][:,:3]@r.T;row[key]=np.c_[n,row[key][:,3]-n@p]
    corners=np.array(list(itertools.product(*zip(row['low'],row['high']))))@r.T+p
    row.update(low=corners.min(0),high=corners.max(0));return row


def screen(geometry,fit_file,out):
    g=json.loads(geometry.read_text());fits=json.loads(fit_file.read_text());common.require(g['number']==fits['source']==406,'Exact406 required')
    for ref in fits['inputs']:common.verify(ref)
    candidate=Path(common.verify(g['source_candidate'])).parent;spec,colliders,_,unsupported,_=audit.inventory(candidate)
    common.require(not unsupported,'Unsupported original native collider')
    stage=Usd.Stage.Open(str(candidate/spec['scene']));cache=UsdGeom.XformCache();model,_=ik.load_candidate(candidate)
    _,original=box.inspect(candidate);results=[]
    for result in fits['results']:
        if not result['fit']['success']:continue
        fit=result['fit'];q={**spec['initial_joint_positions_rad'],**fit['hand_joint_targets_rad']}
        target=ik.pose_matrix(**fit['palm_pose']);delta=target@np.linalg.inv(model.forward(q,model.palm_body))
        fixture=box.support_from_feature(original['table_low_m'],original['table_high_m'],original['combined_com_m'],result['pair']['points'][0])
        table_t=np.eye(4);table_t[:3,:3]=np.diag(fixture['dimensions_m']);table_t[:3,3]=fixture['center_m'];inner,outer,low,high=audit.geometry('Cube',table_t,size=1)
        scene=[{'path':'/World/Table','owner':'/World/Table','inner':inner,'outer':outer,'low':low,'high':high}]
        for row in colliders:
            if row['role']!='object':continue
            old=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(row['owner'])),float).T
            actual=ik.pose_matrix(**g['measured_body_poses'][row['owner']]);scene.append(moved(row,actual@np.linalg.inv(old)))
        pairs=[]
        for row in colliders:
            if not row['path'].startswith('/World/Robot/RightHand/'):continue
            old=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(row['owner'])),float).T
            actual=delta@model.forward(q,row['owner']);a=moved(row,actual@np.linalg.inv(old))
            for b in scene:
                if np.any(np.minimum(a['high'],b['high'])<np.maximum(a['low'],b['low'])-1e-8):continue
                inner=audit.convex_intersection_radius(a['inner'],b['inner']);outer=audit.convex_intersection_radius(a['outer'],b['outer'])
                pairs.append({'robot_collider':a['path'],'robot_body':a['owner'],'scene_collider':b['path'],'scene_body':b['owner'],
                              'input_inner_intersection_radius_m':inner,'input_outer_intersection_radius_m':outer})
        results.append({'facet_index':result['facet_index'],'fixture':fixture,'pairs':pairs,
                        'positive_input_overlap_pairs':[r for r in pairs if r['input_inner_intersection_radius_m']>1e-7]})
    common.write(out,{'schema':'arctic.persona20.free_hand_collision_screen/1','source':406,'scope':'All enabled native right-hand colliders versus measured source bodies and explicit prospective shortened support; free palm only, no arm/path/PhysX certificate',
        'inputs':[common.artifact(p) for p in (geometry,fit_file,Path(__file__),Path(audit.__file__),Path(box.__file__))],
        'new_model_calls':0,'new_simulations':0,'native_qualified':False,'results':results})
    print(json.dumps([{'facet':r['facet_index'],'positive_pairs':r['positive_input_overlap_pairs']} for r in results]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--geometry',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();screen(a.geometry.resolve(),a.fit.resolve(),a.out.resolve())
