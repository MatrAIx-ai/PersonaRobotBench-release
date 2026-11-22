"""Bounded CPU search of unused native finger postures, selected grip fixed."""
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
import arctic_persona20_box_hand_screen as screen


def search(geometry,previous,out):
    g=json.loads(geometry.read_text());old=json.loads(previous.read_text())
    for ref in old['inputs']:common.verify(ref)
    candidate=Path(common.verify(g['source_candidate'])).parent;model,spec=ik.load_candidate(candidate)
    _,colliders,_,unsupported,_=audit.inventory(candidate);common.require(not unsupported,'Unsupported collider')
    stage=Usd.Stage.Open(str(candidate/spec['scene']));cache=UsdGeom.XformCache()
    matrices={r['owner']:np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(r['owner'])),float).T for r in colliders}
    objects=[screen.moved(r,ik.pose_matrix(**g['measured_body_poses'][r['owner']])@np.linalg.inv(matrices[r['owner']])) for r in colliders if r['role']=='object']
    row=copy.deepcopy(next(r for r in old['results'] if r['fit']['success']));q={**spec['initial_joint_positions_rad'],**row['fit']['hand_joint_targets_rad']}
    target=ik.pose_matrix(**row['fit']['palm_pose']);delta=target@np.linalg.inv(model.forward(q,model.palm_body));trials=[]
    for finger in ('index','ring','pinky'):
        relevant=[r for r in colliders if f'/right_{finger}_' in r['path']]
        names=[f'right_{finger}_{n}' for n in ('MCP_FE','MCP_AA','PIP','DIP')]
        choices=[]
        for name in names:
            lo,hi=spec['joints'][name]['limits_rad'];choices.append([lo,(lo+hi)/2,hi])
        best=None
        for values in itertools.product(*choices):
            pose={**q,**dict(zip(names,values))};worst=-1.;pairs=[]
            for r in relevant:
                a=screen.moved(r,delta@model.forward(pose,r['owner'])@np.linalg.inv(matrices[r['owner']]))
                for b in objects:
                    if np.any(np.minimum(a['high'],b['high'])<np.maximum(a['low'],b['low'])-1e-8):continue
                    radius=audit.convex_intersection_radius(a['outer'],b['outer']);worst=max(worst,radius)
                    if radius>1e-7:pairs.append({'hand':a['owner'],'object':b['owner'],'radius_m':radius})
            trial={'finger':finger,'targets':dict(zip(names,values)),'worst_input_intersection_radius_m':worst,'overlap_pairs':pairs}
            trials.append(trial)
            if best is None or worst<best['worst_input_intersection_radius_m']:best=trial
            if worst< -1e-5:break
        q.update(best['targets'])
    for name in row['fit']['hand_joint_targets_rad']:row['fit']['hand_joint_targets_rad'][name]=q[name]
    # Only unrelated finger joints changed; thumb/middle FK must be identical.
    original_q={**spec['initial_joint_positions_rad'],**old['results'][0]['fit']['hand_joint_targets_rad']}
    for feature in row['features']:
        common.require(np.array_equal(model.forward(q,feature['body']),model.forward(original_q,feature['body'])),'Unused-finger search moved selected/opposing contact')
    out.mkdir(parents=True,exist_ok=False)
    common.write(out/'cpu_fit.json',{'schema':'arctic.persona20.middle_thumb_cpu_fit/1','source':406,'status':'CPU_ONLY_NOT_NATIVE_QUALIFIED',
        'selected_contact_link':'right_middle_elastomer','opposing_contact_link':'right_thumb_elastomer',
        'original_native_limits_materials_and_checker_thresholds_unchanged':True,'source_arrays_changed':False,
        'search_scope':'At most3^4 native-bound postures per unused finger; first>10micrometre input-hull separation stops that finger search; this is CPU search termination, not task acceptance.',
        'inputs':[common.artifact(p) for p in (geometry,previous,Path(__file__),Path(screen.__file__),Path(audit.__file__))],
        'model_calls':0,'new_simulations':0,'trials':trials,'results':[row]})
    screen.screen(geometry,out/'cpu_fit.json',out/'whole_hand_input_screen.json')
    print(json.dumps({'bounded_postures_tested':len(trials),'unchanged_selected_opposing_fk':True}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--geometry',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();search(a.geometry.resolve(),a.previous.resolve(),a.out.resolve())
