"""All enabled native robot colliders along bounded406 motor interpolation."""
import argparse
import json
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom
import arctic_persona_pilot as common
import arctic_g1_kinematics as ik
import arctic_g1_grasp_run as worker
import audit_arctic_g1_initial_collisions as audit
from arctic_persona20_box_hand_screen import moved


def screen(candidate,plan_path,geometry,out):
    spec,colliders,disabled,unsupported,_=audit.inventory(candidate);common.require(spec['number']==406 and not unsupported,'Exact complete406 colliders required')
    g=json.loads(geometry.read_text());common.verify(g['original_measured_raw_trace'])
    model,_=ik.load_candidate(candidate);plan=json.loads(plan_path.read_text());worker.validate_plan(plan,spec)
    stage=Usd.Stage.Open(str(candidate/spec['scene']));cache=UsdGeom.XformCache()
    scene=[]
    for row in colliders:
        if row['role']=='table':scene.append(row)
        elif row['role']=='object':
            old=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(row['owner'])),float).T
            actual=ik.pose_matrix(**g['measured_body_poses'][row['owner']]);scene.append(moved(row,actual@np.linalg.inv(old)))
    old=model.poses(spec['initial_joint_positions_rad']);robots=[r for r in colliders if r['role']=='robot']
    current=dict(spec['initial_joint_positions_rad']);samples=[];pairs=[]
    for i,step in enumerate(plan['steps']):
        end={**current,**step['joint_targets_rad']}
        for u in np.linspace(0,1,25):
            f=float(u*u*(3-2*u))
            # Preserve exact unchanged/end-point commands; weighted sums of
            # identical native-limit floats can spuriously escape by one ULP.
            q={n:current[n] if f==0 or current[n]==end[n] else end[n] if f==1 else current[n]+(end[n]-current[n])*f for n in current}
            poses=model.poses(q);count=0
            for r in robots:
                a=moved(r,poses[r['owner']]@np.linalg.inv(old[r['owner']]))
                for b in scene:
                    if np.any(np.minimum(a['high'],b['high'])<np.maximum(a['low'],b['low'])-1e-8):continue
                    inner=audit.convex_intersection_radius(a['inner'],b['inner']);outer=audit.convex_intersection_radius(a['outer'],b['outer'])
                    if outer>1e-7:
                        count+=1;pairs.append({'step':i,'fraction':float(u),'robot_body':a['owner'],'robot_collider':a['path'],
                            'scene_body':b['owner'],'scene_collider':b['path'],'scene_role':b['role'],
                            'inner_intersection_radius_m':inner,'outer_intersection_radius_m':outer})
            samples.append({'step':i,'fraction':float(u),'intersecting_pairs':count})
        current=end
    nonhand=[r for r in pairs if not r['robot_body'].startswith('/World/Robot/RightHand/') or r['scene_role']=='table']
    common.write(out,{'source':406,'status':'CPU_PATH_MEASURED_BASELINE_INPUT_HULL_DIAGNOSIS','inputs':[common.artifact(p) for p in (candidate/'g1_candidate.json',plan_path,geometry,Path(__file__),Path(audit.__file__))],
        'samples':samples,'intersections':pairs,'table_or_nonright_hand_intersections':nonhand,'native_robot_colliders':len(robots),'disabled_colliders':disabled,
        'maximum_input_intersection_radius_m':max((r['outer_intersection_radius_m'] for r in pairs),default=0),
        'scope':'75 positive or25 wrong native motor-interpolation samples versus same-source measured passive body poses and prospective support. No continuous/self-collision/cooked-hull/dynamic certificate; original measured task and physical checks remain required.',
        'source_arrays_changed':False,'native_qualification':False,'new_simulations':0,'model_calls':0})
    print(json.dumps({'samples':len(samples),'intersection_rows':len(pairs),'table_or_nonright_hand':len(nonhand),'max_radius_m':max((r['outer_intersection_radius_m'] for r in pairs),default=0)}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--plan',type=Path,required=True);p.add_argument('--geometry',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();screen(a.candidate.resolve(),a.plan.resolve(),a.geometry.resolve(),a.out.resolve())
