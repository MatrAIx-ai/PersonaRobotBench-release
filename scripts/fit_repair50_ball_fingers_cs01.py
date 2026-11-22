"""Opt-in, geometry-inferred Dex3 fingers; original body/timing stay immutable.

This is a clearance candidate generator, never a physical-success certificate.
Sphere radius and center are fixed; no object constraints or launch velocities.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from pxr import Usd, UsdGeom, UsdPhysics
from interaction_geometry import hand_collision_samples, forward_kinematics
from fit_sports_initial_contact import source_for
from fit_sports_in_hand import surface, distance
from fit_racket_scene_objects import hull, depth, matrix_pose
from audit_initial_prop_overlaps import solid_points

p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);p.add_argument('--number',type=int,required=True)
p.add_argument('--hands',choices=['left','right'],nargs='+',default=['left','right'])
p.add_argument('--fit-center',action='store_true',help='Also fit the prop center within +/-6 cm per palm-local axis; no robot body changes')
p.add_argument('--grasp-opposition',action='store_true',help='Fit opposed thumb/finger contact directions, with wider object-only center seeds')
p.add_argument('--contact-fingers',choices=['thumb','index','middle'],nargs='+',default=['thumb','index','middle'])
p.add_argument('--opposition-target',type=float,default=-.6)
p.add_argument('--contact-weight',type=float,default=50.)
p.add_argument('--seed-adapter-folder',type=Path)
p.add_argument('--surface-normal-opposition',action='store_true',help='Use exact convex-distance gradients at candidate contacts instead of finger-centroid directions')
p.add_argument('--seed-count',type=int,choices=range(1,7))
p.add_argument('--gravity-support',action='store_true',help='Geometry-only upward contact-normal margin; no future task/trajectory scoring')
p.add_argument('--cached-convex-surfaces',action='store_true',help='Use independently checked cached exact distances/analytic gradients')
a=p.parse_args();assert a.number in (605,606,607)
assert not a.fit_center or len(a.hands)==1
assert not a.grasp_opposition or a.fit_center
assert 'thumb' in a.contact_fingers and len(set(a.contact_fingers))>=2 and -1<=a.opposition_target<0
root=Path(__file__).resolve().parents[1]
if a.cached_convex_surfaces:
    from fit_repair50_bimanual_ball_cs01 import ConvexSurface
def make_contact_geometry(points):return ConvexSurface(points) if a.cached_convex_surfaces else surface({'points':points})
def metric_distance(point,shape):return shape.query(point)[0] if a.cached_convex_surfaces else distance(point,shape)
def metric_normal(point,shape):
    if a.cached_convex_surfaces:return shape.query(point)[1]
    epsilon=1e-6
    return np.array([(distance(point+np.eye(3)[j]*epsilon,shape)-distance(point-np.eye(3)[j]*epsilon,shape))/(2*epsilon) for j in range(3)])
source,motion,sha=source_for(a.number)
row=next(r for r in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if r['number']==a.number)
asset=Usd.Stage.Open(str(root/row['scene']/'initial.usda'))
stage=Usd.Stage.Open(Usd.Stage.Open(str(a.input/'initial.usdc')).Flatten());cache=UsdGeom.XformCache()
ball=stage.GetPrimAtPath('/World/Objects/basketball')
sphere=next(v for v in Usd.PrimRange(ball) if v.IsA(UsdGeom.Sphere))
center=np.asarray(cache.GetLocalToWorldTransform(sphere)).T[:3,3];radius=float(UsdGeom.Sphere(sphere).GetRadiusAttr().Get())
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'fitter_snapshot.py').write_bytes(Path(__file__).read_bytes())
originals={str(v.GetPath()):np.asarray(cache.GetLocalToWorldTransform(v)).T.copy()
           for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if v.HasAPI(UsdPhysics.RigidBodyAPI)}
fingers={};details=[];all_poses={}
contact_normals=[]
for side in a.hands:
    palm,graph,samples=hand_collision_samples(asset,side)
    pm=originals[palm];local_center=(center-pm[:3,3])@pm[:3,:3]
    if np.linalg.norm(local_center)>radius+.23:
        details.append({'side':side,'status':'OUTSIDE_FINGER_REACH'});continue
    names=[j[2] for j in graph if j[5]]
    joints={v.GetName():UsdPhysics.RevoluteJoint(v) for v in asset.Traverse() if v.IsA(UsdPhysics.RevoluteJoint)}
    low=np.deg2rad([joints[n].GetLowerLimitAttr().Get() for n in names])+1e-7
    high=np.deg2rad([joints[n].GetUpperLimitAttr().Get() for n in names])-1e-7
    geometries=[(path,make_contact_geometry(points)) for path,points in samples]
    obstacles=[]
    if a.fit_center:
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
            if not(prim.IsA(UsdGeom.Boundable) and prim.HasAPI(UsdPhysics.CollisionAPI)):continue
            if '/'+side+'_hand/' in str(prim.GetPath()) and '_hand_palm_link/' not in str(prim.GetPath()):continue
            points=(solid_points(prim,cache)-pm[:3,3])@pm[:3,:3]
            gap=np.linalg.norm(np.maximum(np.maximum(points.min(0)-local_center,local_center-points.max(0)),0))
            if gap<radius+(.24 if a.grasp_opposition else .12):obstacles.append(make_contact_geometry(points))
    terminal=('thumb_2_link','index_1_link','middle_1_link')
    target_terminal=tuple(end for end in terminal if end.split('_')[0] in a.contact_fingers)
    terminal_centers={next(end for end in terminal if path.endswith(end)):(path,points.mean(0)) for path,points in samples if path.endswith(terminal)}
    terminal_geometry={next(end for end in terminal if path.endswith(end)):geometry for path,geometry in geometries if path.endswith(terminal)}
    def directions_at(x,poses):
        lc=x[-3:] if a.fit_center else local_center;directions={}
        for end,(path,point) in terminal_centers.items():
            m=poses[path]
            if a.surface_normal_opposition:
                contact=(lc-m[:3,3])@m[:3,:3];shape=terminal_geometry[end]
                gradient=metric_normal(contact,shape)
                v=m[:3,:3]@gradient
            else:v=lc-(m[:3,:3]@point+m[:3,3])
            directions[end]=v/max(np.linalg.norm(v),1e-12)
        return directions
    def opposition(x,poses):
        directions=directions_at(x,poses)
        normal=sum(directions[end] for end in target_terminal if end!='thumb_2_link');normal/=max(np.linalg.norm(normal),1e-12)
        return float(np.dot(directions['thumb_2_link'],normal))
    def evaluate(x):
        poses=forward_kinematics(np.eye(4),graph,dict(zip(names,x[:len(names)])),palm)
        candidate_center=x[-3:] if a.fit_center else local_center
        gaps=[];targets={}
        for path,geometry in geometries:
            m=poses[path];point=(candidate_center-m[:3,3])@m[:3,:3]
            gap=metric_distance(point,geometry)-radius;gaps.append(gap)
            if path.endswith(target_terminal):targets[next(end for end in target_terminal if path.endswith(end))]=gap
        return poses,np.array(gaps),np.array([targets[end] for end in target_terminal])
    def residual(x):
        poses,gaps,targets=evaluate(x)
        extra=np.array([metric_distance(x[-3:],g)-radius for g in obstacles]) if a.fit_center else np.array([])
        opposed=[max(0,opposition(x,poses)-a.opposition_target)*5] if a.grasp_opposition else []
        if a.gravity_support:
            directions=directions_at(x,poses)
            upward=np.mean([(pm[:3,:3]@directions[end])[2] for end in target_terminal])
            opposed.append(max(0,.25-upward)*5.)
        return np.r_[np.minimum(gaps-.00015,0)*2000,(targets-.0003)*a.contact_weight,.002*x[:len(names)],np.minimum(extra-.00015,0)*2000,opposed]
    fits=[]
    seed_fractions=(0.,.25,.65,.5,.75,.5) if a.grasp_opposition else (0.,.25,.65)
    if a.seed_count:seed_fractions=seed_fractions[:a.seed_count]
    for seed,fraction in enumerate(seed_fractions):
        x=np.clip(np.zeros(len(names))*(1-fraction)+(low+high)/2*fraction,low+1e-6,high-1e-6)
        lower,upper=low,high
        if a.fit_center:
            span=.12 if a.grasp_opposition else .06
            seed_center=np.array([[.17,0.,0.],[.17,0.,.075],[.17,0.,-.075]][seed-3]) if a.grasp_opposition and seed>=3 else local_center
            if seed==0 and a.seed_adapter_folder:
                prior=json.loads((a.seed_adapter_folder/'finger_adapter.json').read_text())
                assert prior['source_motion_sha256']==sha and prior['number']==a.number
                x=np.clip([prior['finger_positions_rad'][name] for name in names],low+1e-6,high-1e-6)
                point=np.array(json.loads((a.seed_adapter_folder/'fit_report.json').read_text())['sphere_center_m'])
                seed_center=(point-pm[:3,3])@pm[:3,:3]
            x=np.r_[x,np.clip(seed_center,local_center-span+1e-7,local_center+span-1e-7)];lower=np.r_[low,local_center-span];upper=np.r_[high,local_center+span]
        fit=least_squares(residual,x,bounds=(lower,upper),max_nfev=180)
        fits.append(fit);print('FIT',a.number,side,fraction,float(np.linalg.norm(fit.fun)),flush=True)
    best=min(fits,key=lambda f:np.linalg.norm(f.fun));poses,gaps,targets=evaluate(best.x)
    fingers.update(dict(zip(names,map(float,best.x[:len(names)]))))
    if a.fit_center:
        previous_center=center.copy();center=pm[:3,:3]@best.x[-3:]+pm[:3,3]
        m=np.asarray(cache.GetLocalToWorldTransform(ball)).T;m[:3,3]+=center-previous_center;matrix_pose(ball,m)
    all_poses.update({path:pm@m for path,m in poses.items() if path!=palm})
    details.append({'side':side,'minimum_sphere_gap_m':float(gaps.min()),'terminal_gaps_m':targets.tolist(),
                    'targeted_terminal_links':list(target_terminal),'requested_normal_dot_max':a.opposition_target,
                    'contact_terminals_within_1mm':int((abs(targets)<.001).sum()),'residual':float(np.linalg.norm(best.fun)),
                    'thumb_vs_other_finger_normal_dot':opposition(best.x,poses),
                    'opposition_method':'Exact convex-distance surface gradient' if a.surface_normal_opposition else 'Finger collision-mesh centroid direction'})
    if (abs(targets)<.001).all():
        for path,geometry in geometries:
            if not path.endswith(target_terminal):continue
            m=poses[path];point=((best.x[-3:] if a.fit_center else local_center)-m[:3,3])@m[:3,:3];epsilon=1e-6
            normal=metric_normal(point,geometry)
            normal=pm[:3,:3]@m[:3,:3]@normal;contact_normals.append(normal/max(np.linalg.norm(normal),1e-12))
for path,m in all_poses.items():
    matrix_pose(stage.GetPrimAtPath(path),m);UsdGeom.Xformable(stage.GetPrimAtPath(path)).SetResetXformStack(True)
cache=UsdGeom.XformCache();ball_gaps=[];shapes=[]
for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
    if not(v.HasAPI(UsdPhysics.CollisionAPI) and v.IsA(UsdGeom.Boundable) and UsdPhysics.CollisionAPI(v).GetCollisionEnabledAttr().Get()!=False):continue
    points=solid_points(v,cache);gap=distance(center,surface({'points':points}))-radius
    ball_gaps.append({'path':str(v.GetPath()),'gap_m':gap})
    if '/left_hand/' in str(v.GetPath()) or '/right_hand/' in str(v.GetPath()):shapes.append((str(v.GetPath()),hull(points)))
self_hits=[]
for i,(path,shape) in enumerate(shapes):
    for other,other_shape in shapes[i+1:]:
        finger=next((s for s in ('thumb','index','middle') if s in path),None)
        other_finger=next((s for s in ('thumb','index','middle') if s in other),None)
        if finger is None or other_finger is None or finger==other_finger:continue
        d=depth(shape,other_shape)
        if d>1e-7:self_hits.append({'a':path,'b':other,'interior_radius_m':d})
assert hashlib.sha256(motion.read_bytes()).hexdigest()==sha
for path,m in originals.items():
    if path not in all_poses:assert np.max(abs(np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T-m))<1e-10
report={'number':a.number,'scope':'INFERRED_FINGERS_CLEARANCE_ONLY','observed':False,'source_body_modified':False,
        'gravity_support_geometry_objective':a.gravity_support,'cached_exact_convex_distance':a.cached_convex_surfaces,
        'sphere_center_m':center.tolist(),'sphere_radius_m':radius,'hands':details,'self_collisions':self_hits,
        'minimum_robot_sphere_gap_m':min(x['gap_m'] for x in ball_gaps),'physical_success':'NOT_VALIDATED'}
if len(contact_normals)>=2:
    from ball_grasp_wrench import static_load_test
    report['static_point_contact_load_test']=static_load_test(contact_normals,radius,float(UsdPhysics.MassAPI(ball).GetMassAttr().Get()))
clear=not self_hits and report['minimum_robot_sphere_gap_m']>=-1e-7
report['status']='CLEARANCE_CANDIDATE' if clear else 'REJECTED_INITIAL_OVERLAP'
if a.grasp_opposition:
    achieved=bool(details) and all(
        item.get('contact_terminals_within_1mm',0)>=len(a.contact_fingers)
        and item.get('thumb_vs_other_finger_normal_dot',1.)<=a.opposition_target
        for item in details)
    report['requested_grasp_fit_targets_status']='MET_GEOMETRY_ONLY' if achieved else 'NOT_MET_DO_NOT_TREAT_CLEARANCE_AS_GRASP'
    report['requested_grasp_fit_targets_scope']='All requested fingertips within 1 mm and requested opposing-normal target; not physical stability'
report['fitter_sha256']=hashlib.sha256((a.output/'fitter_snapshot.py').read_bytes()).hexdigest()
(a.output/'fit_report.json').write_text(json.dumps(report,indent=2))
adapter={'schema':'inferred-dex3-constant-v1','number':a.number,'observed':False,
         'provenance':'Explicitly authorized separate geometry-inferred fingers, not source observations',
         'source_motion_sha256':sha,'original_timestamp_sha256':hashlib.sha256(source['target_times_seconds'].tobytes()).hexdigest(),
         'finger_positions_rad':fingers}
(a.output/'finger_adapter.json').write_text(json.dumps(adapter,indent=2))
stage.GetRootLayer().Export(str(a.output/'private_adapted_initial.usdc'))
if a.fit_center and clear:
    import shutil
    folder=a.output/'scene'/str(a.number);folder.mkdir(parents=True)
    for path,m in originals.items():
        if path in all_poses:
            matrix_pose(stage.GetPrimAtPath(path),m);UsdGeom.Xformable(stage.GetPrimAtPath(path)).SetResetXformStack(True)
    stage.GetRootLayer().Export(str(folder/'initial.usdc'))
    meta=json.loads((a.input/'fit.json').read_text());meta['objects'][0]['position_m']=center.tolist()
    meta['geometry_inferred_finger_scene_center_fit']={'center_m':center.tolist(),'maximum_local_search_displacement_per_axis_m':.12 if a.grasp_opposition else .06,'opposed_contact_geometry_requested':a.grasp_opposition,'physical_success':'NOT_VALIDATED'}
    (folder/'fit.json').write_text(json.dumps(meta,indent=2));shutil.copy2(a.input/'private_scoring_config.json',folder/'private_scoring_config.json')
print(json.dumps(report),flush=True)
