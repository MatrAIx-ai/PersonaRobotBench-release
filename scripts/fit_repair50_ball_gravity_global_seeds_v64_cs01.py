"""Alternative real-surface initial contact hypotheses; canonical object and immutable source.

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
    if np.linalg.norm(np.maximum(np.maximum(points.min(0)-center,center-points.max(0)),0))>radius+.65:continue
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
        if shape['owner'].startswith('/World/Robot/right_hand/'):
            targets.append(gap);records.append(dict(owner=shape['owner'],shape_index=len(gaps)-1,gap_m=float(gap),normal_palm=(m[:3,:3]@n).tolist()))
        points=shape['vertices']@m[:3,:3].T+m[:3,3];bounds.append((points.min(0),points.max(0)))
    overlap=[]
    for i,j in pair_indices:
        if (np.maximum(bounds[j][0]-bounds[i][1],bounds[i][0]-bounds[j][1])>.002).any():overlap.append(0.);continue
        overlap.append(min(distance(all_shapes[i]['coal'],poses[i],all_shapes[j]['coal'],poses[j])-.0005,0.))
    return fk,np.array(gaps),np.array(targets),np.array(overlap),records
def residual(x):
    _,gaps,targets,overlap,_=evaluate(x)
    return np.r_[np.minimum(gaps-.00015,0)*2000,(targets-.0003)*80,overlap*2000,x[:-3]*.001]
lo=np.r_[loq,[-.20,-.20,-.20]];hi=np.r_[hiq,[.28,.20,.20]]
from scipy.optimize import linprog, nnls
assert a.number==606 and abs(radius-.105)<1e-9 and abs(mass-.6)<1e-6
warm_report=json.loads((a.warm_geometry/'report.json').read_text())
assert warm_report['is_canonical_radius']
warm_fingers=json.loads((a.warm_geometry/'finger_adapter.json').read_text())
start=np.r_[[warm_fingers['finger_positions_rad'][n] for n in names],warm_report['ball_center_palm_m']]
load=np.r_[pm[:3,:3].T@np.array([0.,0.,mass*9.81]),np.zeros(3)]
friction=.9;normal_cap=10.;joint_torque_cap=1.4
# Different proximal/distal contacts; palm contact is explicitly optional.
hypotheses=[('index_0','middle_0','thumb_1'),('index_1','middle_0','thumb_1'),
 ('index_0','middle_1','thumb_2'),('index_1','middle_1','thumb_1'),
 ('index_0','middle_0','thumb_0'),('index_1','middle_1','thumb_2'),
 ('palm','index_0','thumb_1'),('palm','middle_0','thumb_1'),
 ('palm','index_1','thumb_0'),('palm','middle_1','thumb_0'),
 ('index_0','middle_1','thumb_1'),('index_1','middle_0','thumb_0')]

def kind(record):
    return record['owner'].split('/')[-1].replace('right_hand_','').replace('_link','')

def active_contacts(records):
    # Absolutely no far collider is granted fictitious support. Positive gap
    # <=1mm is a finite skin/contact hypothesis, checked again by actual PhysX.
    return [r for r in records if -1e-7<=r['gap_m']<=.001]

def force_model(x,records,with_joint_torques=False):
    eligible=active_contacts(records);columns=[];owners=[];torques=[]
    fk=forward_kinematics(np.eye(4),graph,dict(zip(names,x[:-3])),palm)
    for i,record in enumerate(eligible):
        n=np.asarray(record['normal_palm']);n/=np.linalg.norm(n)
        u=np.cross(n,np.eye(3)[np.argmin(abs(n))]);u/=np.linalg.norm(u);v=np.cross(n,u)
        jac=np.zeros((3,len(names)))
        if with_joint_torques:
            point=x[-3:]-(radius+record['gap_m'])*n
            owner=record['owner'];m=fk.get(owner,np.eye(4))
            local=(point-m[:3,3])@m[:3,:3]
            for j in range(len(names)):
                q=x[:-3].copy();q[j]+=1e-5
                changed=forward_kinematics(np.eye(4),graph,dict(zip(names,q)),palm).get(owner,np.eye(4))
                jac[:,j]=(changed[:3,:3]@local+changed[:3,3]-point)/1e-5
        for angle in np.linspace(0,2*np.pi,16,endpoint=False):
            f=n+friction*(np.cos(angle)*u+np.sin(angle)*v)
            columns.append(np.r_[f,np.cross(-radius*n,f)/radius]);owners.append(i)
            if with_joint_torques:torques.append(-jac.T@f)
    if not columns:return eligible,None,None,None
    matrix=np.asarray(columns).T
    bounds=np.array([[float(owner==i) for owner in owners] for i in range(len(eligible))])
    return eligible,matrix,bounds,np.array(torques).T if with_joint_torques else None

def geom_residual(x,hypothesis,include_support=False):
    _,gaps,_,overlap,records=evaluate(x)
    selected=np.array([min((r['gap_m'] for r in records if kind(r)==wanted),key=abs) for wanted in hypothesis])
    geometry=np.r_[np.minimum(gaps-.00015,0)*2000,(selected-.0003)*100,overlap*2000,x[:-3]*.001]
    if not include_support:return geometry
    eligible,matrix,bounds,_=force_model(x,records)
    error=load.copy();caps=np.zeros(len(records))
    if matrix is not None:
        force,_=nnls(np.vstack([matrix,np.eye(matrix.shape[1])*.01]),np.r_[load,np.zeros(matrix.shape[1])],maxiter=2000)
        error=matrix@force-load
        for i,record in enumerate(eligible):caps[records.index(record)]=max(float(bounds[i]@force-normal_cap),0)
    return np.r_[geometry,error*.15,caps*.05]

def absolute_jac(function,x):
    base=function(x);cols=[]
    for j in range(len(x)):
        step=1e-4 if hi[j]-x[j]>=1e-4 else -min(1e-4,x[j]-lo[j])
        assert abs(step)>1e-12
        candidate=x.copy();candidate[j]+=step;cols.append((function(candidate)-base)/step)
    return np.asarray(cols).T

# Seed genuinely different regions above existing hand surfaces. Initial ball
# centers depend on gravity/geometry only; all canonical physics stays fixed.
up=load[:3]/np.linalg.norm(load[:3])
first=np.cross(up,np.eye(3)[np.argmin(abs(up))]);first/=np.linalg.norm(first)
second=np.cross(up,first)
directions=[up]+[(up+strength*(np.cos(angle)*first+np.sin(angle)*second))/np.linalg.norm(up+strength*(np.cos(angle)*first+np.sin(angle)*second))
                 for strength in (.7,1.5,3.) for angle in np.linspace(0,2*np.pi,8,endpoint=False)]
seed_candidates=[]
rng=np.random.default_rng(640606)
configurations=[start[:-3],np.clip(np.zeros(len(names)),loq,hiq),(loq+hiq)/2]+[rng.uniform(loq,hiq) for _ in range(24)]
for config_id,q in enumerate(configurations):
    _,_,_,robot_overlap,_=evaluate(np.r_[q,start[-3:]])
    if np.any(robot_overlap < -1e-7):continue
    transforms=forward_kinematics(np.eye(4),graph,dict(zip(names,q)),palm)
    for shape in all_shapes:
        if not shape['owner'].startswith('/World/Robot/right_hand/'):continue
        m=transforms.get(shape['owner'],np.eye(4))
        vertices=shape['vertices']@m[:3,:3].T+m[:3,3]
        for direction_id,normal in enumerate(directions):
            point=vertices[np.argmax(vertices@normal)]
            center_candidate=point+(radius+.0003)*normal
            candidate=np.r_[q,center_candidate]
            if np.any(candidate<=lo) or np.any(candidate>=hi):continue
            _,gaps,_,overlap,records=evaluate(candidate)
            if gaps.min() < -1e-7 or np.any(overlap < -1e-7):continue
            by_kind={}
            for record in records:
                key=kind(record)
                if key not in by_kind or abs(record['gap_m'])<abs(by_kind[key]['gap_m']):by_kind[key]=record
            nearest=sorted(by_kind.values(),key=lambda r:abs(r['gap_m']))[:3]
            seed_candidates.append(dict(config_id=config_id,direction_id=direction_id,
                support_owner=shape['owner'],position=candidate.tolist(),
                hypothesis=[kind(r) for r in nearest],nearest_gap_sum_m=sum(abs(r['gap_m']) for r in nearest)))
# Retain at most two per source-independent finger configuration, with distinct centers.
selected=[];branch_counts={}
for seed in sorted(seed_candidates,key=lambda r:r['nearest_gap_sum_m']):
    branch=seed['config_id']
    if branch_counts.get(branch,0)>=2:continue
    if any(np.linalg.norm(np.array(seed['position'][-3:])-np.array(old['position'][-3:]))<.012
           and seed['config_id']==old['config_id'] for old in selected):continue
    selected.append(seed);branch_counts[branch]=branch_counts.get(branch,0)+1
seed_candidates=selected[:10]
assert hashlib.sha256(motion.read_bytes()).hexdigest()==source_sha
(a.output/'gravity_seed_candidates.json').write_text(json.dumps(dict(
    status='INITIAL_GEOMETRY_SEEDS_NOT_TASK_RESULTS',samples=seed_candidates,
    source_body_and_wrist_changes=False,canonical_radius_mass_material_changes=False),indent=2))
print('GRAVITY_SURFACE_SEEDS',len(seed_candidates),flush=True)
rows=[]
for seed,seed_record in enumerate(seed_candidates):
    hypothesis=seed_record['hypothesis']
    candidate=np.array(seed_record['position'])
    initial_function=lambda x:geom_residual(x,hypothesis,False)
    fit=least_squares(initial_function,np.clip(candidate,lo+1e-7,hi-1e-7),jac=lambda x:absolute_jac(initial_function,x),bounds=(lo,hi),max_nfev=60,ftol=1e-6)
    fk,gaps,_,overlap,records=evaluate(fit.x)
    if gaps.min()>=-1e-6 and len(active_contacts(records))>=3:
        support_function=lambda x:geom_residual(x,hypothesis,True)
        fit=least_squares(support_function,np.clip(fit.x,lo+1e-7,hi-1e-7),jac=lambda x:absolute_jac(support_function,x),bounds=(lo,hi),max_nfev=40,ftol=1e-6)
        fk,gaps,_,overlap,records=evaluate(fit.x)
    eligible,matrix,bounds,torque=force_model(fit.x,records,True)
    lp=None
    if matrix is not None:
        lp=linprog(np.ones(matrix.shape[1]),A_eq=matrix,b_eq=load,
            A_ub=np.vstack([bounds,torque,-torque]),
            b_ub=np.r_[np.full(len(eligible),normal_cap),np.full(len(names)*2,joint_torque_cap)],
            bounds=(0,None),method='highs')
    clear=bool(gaps.min()>=-1e-7 and np.all(overlap>=-1e-7))
    static=bool(lp is not None and lp.success)
    accepted=clear and static and len(eligible)>=3
    out=a.output/f'seed_{seed}';out.mkdir()
    row=dict(number=a.number,seed=seed,contact_hypothesis=list(hypothesis),initial_seed_geometry=seed_record,
        status='INITIAL_GRASP_GEOMETRY_AND_LIMITED_TORQUE_CANDIDATE' if accepted else 'REJECTED_INITIAL_CONTACT_HYPOTHESIS',
        minimum_ball_gap_m=float(gaps.min()),robot_distance_penalty_max_m=float(-overlap.min()),
        actual_near_contacts=eligible,all_right_hand_surface_gaps=records,
        limited_static_contact_and_torque_feasible=static,
        source_arrays_or_timestamps_modified=False,body_and_wrist_poses_modified=False,
        radius_m=radius,mass_kg=mass,ball_center_palm_m=fit.x[-3:].tolist(),
        model_assumptions=dict(friction=friction,normal_force_cap_N=normal_cap,joint_contact_torque_cap_Nm=joint_torque_cap,
            uncalibrated_contact_material=True,finite_skin_gap_m=.001,finger_gravity_and_inertia_not_in_static_model=True,
            diagnostic_only_not_physical_success=True),physical_success='NOT_VALIDATED',source_motion_sha256=source_sha)
    if static:
        row['contact_normal_forces_N']=(bounds@lp.x).tolist();row['contact_joint_torques_Nm']=(torque@lp.x).tolist()
        row['balanced_wrench_residual']=(matrix@lp.x-load).tolist()
    (out/'report.json').write_text(json.dumps(row,indent=2))
    adapter=dict(schema='inferred-dex3-constant-v1',number=a.number,observed=False,source_motion_sha256=source_sha,
        original_timestamp_sha256=hashlib.sha256(source['target_times_seconds'].tobytes()).hexdigest(),
        finger_positions_rad={**base_fingers[0],**dict(zip(names,map(float,fit.x[:-3])))},
        provenance='Inferred initial right fingers using explicit alternate real-surface contact hypothesis; no source/body/clock changes; not measured human angles or task success')
    (out/'finger_adapter.json').write_text(json.dumps(adapter,indent=2))
    if accepted:
        preview=Usd.Stage.Open(stage.Flatten())
        for path,m in fk.items():
            if path!=palm:
                matrix_pose(preview.GetPrimAtPath(path),pm@m);UsdGeom.Xformable(preview.GetPrimAtPath(path)).SetResetXformStack(True)
        new_ball=bm.copy();new_ball[:3,3]=pm[:3,:3]@fit.x[-3:]+pm[:3,3];matrix_pose(preview.GetPrimAtPath(ball.GetPath()),new_ball)
        pcache=UsdGeom.XformCache()
        assert all(np.allclose(np.asarray(pcache.GetLocalToWorldTransform(preview.GetPrimAtPath(path))).T,m,atol=1e-10,rtol=0) for path,m in initial_fixed_body_poses.items())
        preview.GetRootLayer().Export(str(out/'private_adapted_initial.usdc'))
    rows.append(row);print('CONTACT_HYPOTHESIS',seed,hypothesis,row['status'],'near',len(eligible),'min_gap',row['minimum_ball_gap_m'],flush=True)
    (a.output/'progress.json').write_text(json.dumps(dict(completed_seeds=len(rows),samples=rows,full_task_acceptances=0),indent=2))
    if accepted:break
assert hashlib.sha256(motion.read_bytes()).hexdigest()==source_sha
(a.output/'report.json').write_text(json.dumps(dict(status='FINISHED_CONTACT_HYPOTHESES_NOT_TASK_ACCEPTANCE',samples=rows,
    canonical_object_mass_radius_materials_modified=False,input_scene_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),
    source_arrays_or_timestamps_modified=False,body_and_wrist_poses_modified=False,physical_success='NOT_VALIDATED'),indent=2))