"""Gravity-aware canonical initial grasp diagnostic; geometry only, immutable source.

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
# Gravity-aware initial geometry search. These are diagnostic force-cone
# hypotheses, never task success, calibrated torque, or dynamic retention.
from scipy.optimize import nnls
canonical_radius=radius
assert abs(radius-.105)<1e-9 and abs(mass-.6)<1e-6
warm_report=json.loads((a.warm_geometry/'report.json').read_text())
warm_fingers=json.loads((a.warm_geometry/'finger_adapter.json').read_text())
assert warm_report['is_canonical_radius']
start=np.r_[[warm_fingers['finger_positions_rad'][n] for n in names],warm_report['ball_center_palm_m']]
load=np.r_[pm[:3,:3].T@np.array([0.,0.,mass*9.81]),np.zeros(3)]
cap=10.; mu=.9

def support(x):
    fk,gaps,targets,overlap,contacts=evaluate(x)
    cols=[];owners=[]
    for i,contact in enumerate(contacts):
        n=np.array(contact['normal_palm']);n/=np.linalg.norm(n)
        u=np.cross(n,np.eye(3)[np.argmin(abs(n))]);u/=np.linalg.norm(u);v=np.cross(n,u)
        for angle in np.linspace(0,2*np.pi,8,endpoint=False):
            force=n+mu*(np.cos(angle)*u+np.sin(angle)*v)
            cols.append(np.r_[force,np.cross(-radius*n,force)/radius]);owners.append(i)
    assert len(contacts)==4
    matrix=np.array(cols).T
    # Positive regularization makes the eliminated force estimate unique;
    # contact-force caps below are penalties and must be independently checked.
    forces,_=nnls(np.vstack([matrix,np.eye(len(cols))*.01]),np.r_[load,np.zeros(len(cols))],maxiter=1000)
    totals=np.bincount(owners,weights=forces,minlength=4)
    return gaps,targets,overlap,contacts,matrix@forces-load,totals

def gravity_residual(x):
    gaps,targets,overlap,contacts,error,forces=support(x)
    return np.r_[np.minimum(gaps-.00015,0)*2000,(targets-.0003)*80,
                 overlap*2000,error*.1,np.maximum(forces-cap,0)*.05,x[:-3]*.001]

def jacobian(x):
    base=gravity_residual(x);jac=np.zeros((len(base),len(x)))
    for j in range(len(x)):
        step=min(1e-4,hi[j]-x[j])
        if step<1e-8:step=-1e-4
        y=x.copy();y[j]+=step;jac[:,j]=(gravity_residual(y)-base)/step
    return jac

(a.output/'geometry_dependency_snapshot.py').write_bytes(Path(__file__).with_name('fit_repair50_ball_continuation_v39_cs01.py').read_bytes())
rng=np.random.default_rng(49);rows=[]
for seed in range(3):
    x=start.copy()
    if seed:x[:-3]+=rng.normal(0,.16,len(names))
    count=[0]
    def logged(x):
        result=gravity_residual(x);count[0]+=1
        if count[0]%20==0:
            print('GRAVITY_GEOMETRY',seed,count[0],float(np.linalg.norm(result)),flush=True)
        return result
    fit=least_squares(logged,np.clip(x,lo+1e-7,hi-1e-7),jac=jacobian,bounds=(lo,hi),max_nfev=100,ftol=1e-6,xtol=1e-7,gtol=1e-6)
    gaps,targets,overlap,contacts,error,forces=support(fit.x)
    exact=static_load_test([c['normal_palm'] for c in contacts],radius,mass,friction=mu,normal_force_limit=cap,load_direction=load[:3])
    clear=bool(gaps.min()>=-1e-7 and np.all(abs(targets)<=.001) and np.all(overlap>=-1e-7))
    row=dict(number=a.number,seed=seed,status='STATIC_MODEL_AND_GEOMETRY_CANDIDATE' if clear and exact['status']=='FEASIBLE_LIMITED_STATIC_LOAD_MODEL' else 'REJECTED_INITIAL_GRASP_CANDIDATE',
             minimum_ball_gap_m=float(gaps.min()),target_contacts=contacts,robot_signed_distance_residual_max_m=float(-overlap.min()),
             force_residual_N_equivalent=error.tolist(),approximate_normal_forces_N=forces.tolist(),static_load_model=exact,
             source_arrays_or_timestamps_modified=False,body_and_wrist_poses_modified=False,
             radius_m=radius,mass_kg=mass,ball_center_palm_m=fit.x[-3:].tolist(),physical_success='NOT_VALIDATED',
             optimizer_nfev=int(fit.nfev),source_motion_sha256=source_sha,
             parent_finger_adapter_sha256=hashlib.sha256((a.warm_geometry/'finger_adapter.json').read_bytes()).hexdigest())
    out=a.output/f'seed_{seed}';out.mkdir()
    adapter=dict(schema='inferred-dex3-constant-v1',number=a.number,observed=False,source_motion_sha256=source_sha,
                 original_timestamp_sha256=hashlib.sha256(source['target_times_seconds'].tobytes()).hexdigest(),
                 finger_positions_rad={**base_fingers[0],**dict(zip(names,map(float,fit.x[:-3])))},
                 provenance='Independent gravity-aware initial geometry fit; unobserved right finger adapter; original body and clock unchanged; no dynamic/task success')
    (out/'finger_adapter.json').write_text(json.dumps(adapter,indent=2));(out/'report.json').write_text(json.dumps(row,indent=2))
    rows.append(row);print('GRAVITY_SEED_RESULT',seed,row['status'],row['minimum_ball_gap_m'],exact['status'],flush=True)
    (a.output/'progress.json').write_text(json.dumps(dict(completed_seeds=len(rows),samples=rows),indent=2))
    if row['status']=='STATIC_MODEL_AND_GEOMETRY_CANDIDATE':break
assert hashlib.sha256(motion.read_bytes()).hexdigest()==source_sha
(a.output/'report.json').write_text(json.dumps(dict(status='FINISHED_INITIAL_GEOMETRY_DIAGNOSTIC_NOT_TASK_ACCEPTANCE',samples=rows,
    input_scene_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),source_arrays_or_timestamps_modified=False,
    canonical_object_mass_radius_materials_modified=False,physical_success='NOT_VALIDATED'),indent=2))