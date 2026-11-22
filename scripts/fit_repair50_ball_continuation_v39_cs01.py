"""Numerical radius continuation toward the unchanged canonical sphere; geometry only, immutable source.

No task goal, runtime ball command, fixture, body or wrist optimization. Only
the unobserved inferred right fingers and initial sphere center are candidates.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.optimize import least_squares
from pxr import Usd,UsdGeom,UsdPhysics
from interaction_geometry import hand_collision_samples,forward_kinematics,joint_graph
from audit_initial_prop_overlaps import solid_points
from fit_repair50_bimanual_ball_cs01 import ConvexSurface
from fit_racket_scene_objects import matrix_pose,hull,depth
from fit_sports_initial_contact import source_for
from inferred_finger_adapter import load_adapter as load_fingers
from ball_grasp_wrench import static_load_test
from convex_signed_distance_coal import convex,distance

p=argparse.ArgumentParser();p.add_argument('--number',type=int,choices=[605,606,607],required=True);p.add_argument('--base-fingers',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--warm-geometry',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=False)
(a.output/'fitter_snapshot.py').write_bytes(Path(__file__).read_bytes())
source,motion,source_sha=source_for(a.number);base_fingers,base_record=load_fingers(a.base_fingers,source,source_sha,a.number);stage=Usd.Stage.Open(Usd.Stage.Open(str(a.input)).Flatten());cache=UsdGeom.XformCache()
root=Path(__file__).resolve().parents[1];row=next(x for x in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==a.number);asset=Usd.Stage.Open(str(root/row['scene']/'initial.usda'))
palm,graph,samples=hand_collision_samples(asset,'right');pm=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(palm))).T
names=[j[2] for j in graph if j[5]];joints={prim.GetName():UsdPhysics.RevoluteJoint(prim) for prim in asset.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)}
loq,hiq=np.deg2rad([[joints[n].GetLowerLimitAttr().Get(),joints[n].GetUpperLimitAttr().Get()] for n in names]).T
ball=stage.GetPrimAtPath('/World/Objects/basketball');bm=np.asarray(cache.GetLocalToWorldTransform(ball)).T
sphere=next(v for v in Usd.PrimRange(ball) if v.IsA(UsdGeom.Sphere));radius=float(UsdGeom.Sphere(sphere).GetRadiusAttr().Get());assert .05<=radius<=.13
mass=float(UsdPhysics.MassAPI(ball).GetMassAttr().Get());assert mass>0
center=np.array([.09,0.,0.])
moving=[];fixed=[];terminals=('right_hand_index_1_link','right_hand_middle_1_link','right_hand_thumb_2_link')
for path,points in samples:moving.append(dict(owner=path,surface=ConvexSurface(points),vertices=points,coal=convex(points)))
owners={s['owner'] for s in moving};_,whole_graph=joint_graph(asset);adjacent={frozenset([j[0],j[1]]) for j in whole_graph}
for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
    if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:continue
    owner=prim
    while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
    if str(owner.GetPath()) in owners:continue
    points=(solid_points(prim,cache)-pm[:3,3])@pm[:3,:3]
    if np.linalg.norm(np.maximum(np.maximum(points.min(0)-center,center-points.max(0)),0))>radius+.38:continue
    fixed.append(dict(owner=str(owner.GetPath()),surface=ConvexSurface(points),vertices=points,coal=convex(points),collider=str(prim.GetPath())))
assert any(s['owner']==palm for s in fixed)
all_shapes=moving+fixed;pair_indices=[]
for i,x in enumerate(moving):
    for j,y in enumerate(all_shapes):
        if j<=i or x['owner']==y['owner'] or frozenset([x['owner'],y['owner']]) in adjacent:continue
        pair_indices.append((i,j))
initial_fixed_body_poses={str(v.GetPath()):np.asarray(cache.GetLocalToWorldTransform(v)).T for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if v.HasAPI(UsdPhysics.RigidBodyAPI) and str(v.GetPath()) not in owners}
def evaluate(x):
    fk=forward_kinematics(np.eye(4),graph,dict(zip(names,x[:-3])),palm);c=x[-3:];gaps=[];targets=[];records=[];poses=[];bounds=[]
    for shape in all_shapes:
        m=fk[shape['owner']] if shape['owner'] in owners else np.eye(4);poses.append(m)
        d,n=shape['surface'].query_signed((c-m[:3,3])@m[:3,:3]);gap=d-radius;gaps.append(gap)
        if shape['owner'].endswith(terminals) or shape['owner']==palm:
            targets.append(gap);records.append(dict(owner=shape['owner'],gap_m=float(gap),normal_palm=(m[:3,:3]@n).tolist()))
        points=shape['vertices']@m[:3,:3].T+m[:3,3];bounds.append((points.min(0),points.max(0)))
    overlap=[]
    for i,j in pair_indices:
        if (np.maximum(bounds[j][0]-bounds[i][1],bounds[i][0]-bounds[j][1])>.002).any():overlap.append(0.);continue
        overlap.append(min(distance(all_shapes[i]['coal'],poses[i],all_shapes[j]['coal'],poses[j])-.0005,0.))
    return fk,np.array(gaps),np.array(targets),np.array(overlap),records
def residual(x):
    _,gaps,targets,overlap,_=evaluate(x)
    return np.r_[np.minimum(gaps-.00015,0)*2000,(targets-.0003)*80,overlap*2000,x[:-3]*.001]
lo=np.r_[loq,[-.08,-.20,-.20]];hi=np.r_[hiq,[.28,.20,.20]]
canonical_radius=radius;warm_report=json.loads((a.warm_geometry/'report.json').read_text());warm_fingers=json.loads((a.warm_geometry/'finger_adapter.json').read_text());assert warm_report['status']=='CLEAR_FOUR_SURFACE_GEOMETRY_CANDIDATE';previous=np.r_[[warm_fingers['finger_positions_rad'].get(n,base_fingers[0][n]) for n in names],warm_report['ball_center_palm_m']];previous_radius=float(warm_report['radius_m']);assert previous_radius<=canonical_radius;seeds=np.linspace(previous_radius,canonical_radius,int(np.ceil((canonical_radius-previous_radius)/.005))+1);rows=[]
for seed_index,radius in enumerate(seeds):
    normal=next(v['normal_palm'] for v in (rows[-1]['contacts'] if rows else warm_report['contacts']) if v['owner']==palm);start=previous.copy();start[-3:]+=(radius-previous_radius)*np.array(normal);fit=least_squares(residual,np.clip(start,lo+1e-8,hi-1e-8),bounds=(lo,hi),max_nfev=180,diff_step=1e-4)
    previous=fit.x.copy();previous_radius=float(radius);fk,gaps,targets,overlap,contacts=evaluate(fit.x);hits=[]
    poses=[fk[s['owner']] if s['owner'] in owners else np.eye(4) for s in all_shapes]
    for i,j in pair_indices:
        x,y=all_shapes[i],all_shapes[j];xm,ym=poses[i],poses[j];xv=x['vertices']@xm[:3,:3].T+xm[:3,3];yv=y['vertices']@ym[:3,:3].T+ym[:3,3]
        if (np.minimum(xv.max(0),yv.max(0))-np.maximum(xv.min(0),yv.min(0))<=0).any():continue
        interior=depth(hull(xv),hull(yv))
        if interior>.0003:hits.append(dict(a=x['owner'],b=y['owner'],interior_radius_m=interior))
    out=a.output/f'seed_{seed_index}';out.mkdir();preview=Usd.Stage.Open(stage.Flatten())
    for path,m in fk.items():
        if path==palm:continue
        matrix_pose(preview.GetPrimAtPath(path),pm@m);UsdGeom.Xformable(preview.GetPrimAtPath(path)).SetResetXformStack(True)
    preview_sphere=preview.GetPrimAtPath(sphere.GetPath());UsdGeom.Sphere(preview_sphere).GetRadiusAttr().Set(float(radius));new_ball=bm.copy();new_ball[:3,3]=pm[:3,:3]@fit.x[-3:]+pm[:3,3];matrix_pose(preview.GetPrimAtPath(ball.GetPath()),new_ball)
    pcache=UsdGeom.XformCache()
    assert all(np.allclose(np.asarray(pcache.GetLocalToWorldTransform(preview.GetPrimAtPath(path))).T,m,rtol=0,atol=1e-10) for path,m in initial_fixed_body_poses.items())
    preview.GetRootLayer().Export(str(out/'private_adapted_initial.usdc'))
    adapter=dict(schema='inferred-dex3-constant-v1',number=a.number,observed=False,source_motion_sha256=source_sha,original_timestamp_sha256=hashlib.sha256(source['target_times_seconds'].tobytes()).hexdigest(),finger_positions_rad={**base_fingers[0],**dict(zip(names,map(float,fit.x[:-3])))},provenance='Independent initial rightfinger four-surface enclosing geometry fit; body/wrists/sourceclock unchanged; not measured finger angles')
    (out/'finger_adapter.json').write_text(json.dumps(adapter,indent=2))
    clear=not hits and gaps.min()>=-1e-7;near=len(targets)==4 and np.all(abs(targets)<=.001)
    near_contacts=[v for v in contacts if abs(v['gap_m'])<=.001]
    static=static_load_test([v['normal_palm'] for v in near_contacts],radius,mass,friction=.9,normal_force_limit=10.,load_direction=pm[:3,:3].T@np.array([0.,0.,1.])) if len(near_contacts)>=3 else None
    row=dict(number=a.number,numerical_radius_continuation_only=True,canonical_radius_m=canonical_radius,is_canonical_radius=bool(abs(radius-canonical_radius)<1e-10),intermediate_size_not_deliverable_or_task_pass=True,mass_kg=mass,static_load_model=static,initial_grasp_gate='Single right hand; bimanual grasp is not required by shooting/bouncing contract',other_hand_initial_fingers_preserved=True,seed=seed_index,status='CLEAR_FOUR_SURFACE_GEOMETRY_CANDIDATE' if clear and near else 'REJECTED_GEOMETRY_OR_MISSING_CONTACT',minimum_ball_gap_m=float(gaps.min()),contacts=contacts,robot_overlaps=hits,residual=float(np.linalg.norm(fit.fun)),ball_center_palm_m=fit.x[-3:].tolist(),radius_m=radius,source_arrays_or_timestamps_modified=False,body_and_wrist_poses_modified=False,task_success='NOT_VALIDATED')
    (out/'report.json').write_text(json.dumps(row,indent=2));rows.append(row);print('ENCLOSING_INITIAL_SEED',seed_index,row['status'],row['minimum_ball_gap_m'],flush=True)
    (a.output/'progress.json').write_text(json.dumps(dict(completed_seeds=len(rows),total_seeds=len(seeds),last=row),indent=2))
assert hashlib.sha256(motion.read_bytes()).hexdigest()==source_sha
(a.output/'report.json').write_text(json.dumps(dict(status='FINISHED_GEOMETRY_SEARCH_NOT_TASK_ACCEPTANCE',samples=rows,source_arrays_or_timestamps_modified=False,input_scene_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),canonical_object_mass_radius_materials_modified=False,numerical_intermediate_radii_are_not_physical_task_results=True,base_finger_adapter_sha256=hashlib.sha256(a.base_fingers.read_bytes()).hexdigest(),inferred_right_finger_angles_only=True,scope='Initial geometry and diagnostic static model; no physical grasp, shot or persona acceptance'),indent=2))
