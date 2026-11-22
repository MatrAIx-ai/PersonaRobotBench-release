"""Initial right-hand-only geometry/wrench hypotheses, not a trajectory or task score.

Only inferred initial fingers and ball initial translation vary. Source body,
wrist pose, clocks, input adapted-ball mass/radius/materials and collision flags freeze.
Requires missing initial source hand categories; emits opt-in initial templates.
"""
from pathlib import Path
import argparse, hashlib, itertools, json
import numpy as np
from scipy.optimize import least_squares, linprog, nnls
from pxr import Usd, UsdGeom, UsdPhysics
from interaction_geometry import joint_graph, hand_collision_samples, forward_kinematics, author_pose
from audit_initial_prop_overlaps import solid_points
from fit_sports_initial_contact import source_for
from inferred_finger_adapter import load_adapter
from convex_signed_distance_coal import convex, distance
from sphere_convex_contact import query, analytic_controls
from fit_racket_scene_objects import matrix_pose

p=argparse.ArgumentParser()
p.add_argument('--number',type=int,choices=[605,606,607],required=True)
p.add_argument('--initial',type=Path,required=True)
p.add_argument('--base-fingers',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--max-seeds',type=int,default=3)
p.add_argument('--max-branches',type=int,default=3)
a=p.parse_args();assert 1<=a.max_seeds<=12 and 1<=a.max_branches<=8
a.output.mkdir(parents=True,exist_ok=False)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
code=Path(__file__).read_bytes();(a.output/'fitter_snapshot.py').write_bytes(code)
source,motion,source_sha=source_for(a.number)
base,base_record=load_adapter(a.base_fingers,source,source_sha,a.number)
root=Path(__import__('fit_sports_initial_contact').__file__).resolve().parents[1]
state=root/'outputs/repair50_20261019/ntu3_source_hand_states_v1'/f'{a.number}_private_source_hand_states.npz'
category_report=state.parent/'report.json'
binding=next(r for r in json.loads(category_report.read_text())['samples'] if r['id']==a.number)
assert binding['baseline_motion_sha256']==source_sha
with np.load(state,allow_pickle=False) as z:
    assert np.array_equal(z['target_times_seconds'],source['target_times_seconds'])
    assert not any(bool(z[side+'_usable_categorical_observation'][0]) for side in ('left','right'))
dependencies={str(path):sha(path) for path in (motion,a.initial,a.base_fingers,state,category_report,Path(__file__))}
for name in ('sphere_convex_contact.py','convex_signed_distance_coal.py','interaction_geometry.py'):
    helper=root/'scripts'/name;dependencies[str(helper)]=sha(helper)
    (a.output/(name+'.snapshot')).write_bytes(helper.read_bytes())
controls=analytic_controls();(a.output/'analytic_geometry_controls.json').write_text(json.dumps(controls,indent=2))
stage=Usd.Stage.Open(Usd.Stage.Open(str(a.initial)).Flatten());cache=UsdGeom.XformCache()
catalog=json.loads((root/'motion_player/task_models/index.json').read_text())
entry=next(r for r in catalog['samples'] if r['number']==a.number)
asset=Usd.Stage.Open(str(root/entry['scene']/'initial.usda'))
_,whole_graph=joint_graph(asset)
adjacent={frozenset([j[0],j[1]]) for j in whole_graph}
palms={};graphs={};names=[];moving_owners=set()
for side in ('left','right'):
    palm,graph,_=hand_collision_samples(asset,side)
    palms[side]=palm;graphs[side]=graph
    names.extend(j[2] for j in graph if j[5]);moving_owners.update(j[1] for j in graph)
assert len(names)==14 and len(set(names))==14
names=[n for n in names if n.startswith('right_')];assert len(names)==7
moving_owners={n for n in moving_owners if '/right_hand/' in n}
joints={v.GetName():UsdPhysics.RevoluteJoint(v) for v in asset.Traverse() if v.IsA(UsdPhysics.RevoluteJoint)}
low_q,high_q=np.deg2rad([[joints[n].GetLowerLimitAttr().Get(),joints[n].GetUpperLimitAttr().Get()] for n in names]).T
fixed_poses={str(v.GetPath()):np.asarray(cache.GetLocalToWorldTransform(v)).T.copy()
             for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if v.HasAPI(UsdPhysics.RigidBodyAPI)}
anchor={side:fixed_poses[palm] for side,palm in palms.items()}
base_q=np.array([base[0][n] for n in names])

def poses(q):
    result=dict(fixed_poses)
    for side in graphs:result.update(forward_kinematics(anchor[side],graphs[side],{**base[0],**dict(zip(names,q))},palms[side]))
    return result

assert all(np.max(abs(m-fixed_poses[path]))<1e-8 for path,m in poses(base_q).items())
shapes=[]
for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
    if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:continue
    owner=prim
    while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
    key=str(owner.GetPath());m=fixed_poses[key]
    assert np.max(abs(m[:3,:3].T@m[:3,:3]-np.eye(3)))<1e-8
    world=solid_points(prim,cache);vertices=(world-m[:3,3])@m[:3,:3]
    corners=np.array(list(itertools.product(*zip(vertices.min(0),vertices.max(0)))))
    side=next((s for s in palms if key.startswith('/World/Robot/'+s+'_hand/')),None)
    shapes.append({'path':str(prim.GetPath()),'owner':key,'geometry':convex(vertices),
                   'corners':corners,'side':side,'moving':key in moving_owners})
pair_ids=[]
for i,x in enumerate(shapes):
    for j,y in enumerate(shapes[i+1:],i+1):
        if not (x['moving'] or y['moving']) or x['owner']==y['owner'] or frozenset((x['owner'],y['owner'])) in adjacent:continue
        pair_ids.append((i,j))
ball=stage.GetPrimAtPath('/World/Objects/basketball')
sphere=next(v for v in Usd.PrimRange(ball) if v.IsA(UsdGeom.Sphere))
radius=float(UsdGeom.Sphere(sphere).GetRadiusAttr().Get());mass=float(UsdPhysics.MassAPI(ball).GetMassAttr().Get())
assert .025<=radius<=.06 and abs(mass-.6*(radius/.105)**3)<1e-6, 'Explicit authorized small-ball variant required; fixed input size/mass during fit'
assert not UsdPhysics.RigidBodyAPI(ball).GetKinematicEnabledAttr().Get()
assert all(UsdPhysics.CollisionAPI(v).GetCollisionEnabledAttr().Get() is not False
           for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Objects')) if v.HasAPI(UsdPhysics.CollisionAPI))
midpoint=np.mean([m[:3,3] for m in anchor.values()],axis=0)
pelvis=fixed_poses['/World/Robot/pelvis'];front=pelvis[:3,0]
lo=np.r_[low_q,midpoint-[.3,.3,.25]];hi=np.r_[high_q,midpoint+[.3,.3,.3]]
initial_center=np.asarray(cache.GetLocalToWorldTransform(sphere)).T[:3,3].copy()
ball_pose=np.asarray(cache.GetLocalToWorldTransform(ball)).T.copy()
load=np.r_[[0.,0.,mass*9.81],np.zeros(3)]
friction=.9;normal_cap=10.;torque_cap=1.4

def evaluate(x):
    world=poses(x[:-3]);gaps=[];records=[];lows=[];highs=[]
    for index,s in enumerate(shapes):
        m=world[s['owner']]
        gap,n,point=query(s['geometry'],m,radius,x[-3:]);gaps.append(gap)
        if s['side'] is not None:
            records.append({'shape_index':index,'owner':s['owner'],'side':s['side'],
                            'gap_m':gap,'normal_world':n.tolist(),'surface_point_world_m':point.tolist()})
        corners=s['corners']@m[:3,:3].T+m[:3,3];lows.append(corners.min(0));highs.append(corners.max(0))
    overlap=np.zeros(len(pair_ids))
    for k,(i,j) in enumerate(pair_ids):
        if (np.maximum(lows[j]-highs[i],lows[i]-highs[j])>.002).any():continue
        one,two=shapes[i],shapes[j]
        overlap[k]=min(distance(one['geometry'],world[one['owner']],two['geometry'],world[two['owner']])-.0005,0.)
    return world,np.asarray(gaps),overlap,records

def force_model(x,records,torques=False):
    contacts=[r for r in records if r['side']=='right' and -1e-7<=r['gap_m']<=.001]
    columns=[];owners=[];joint_columns=[];current=poses(x[:-3])
    for i,r in enumerate(contacts):
        n=np.asarray(r['normal_world']);n/=np.linalg.norm(n)
        u=np.cross(n,np.eye(3)[np.argmin(abs(n))]);u/=np.linalg.norm(u);v=np.cross(n,u)
        jac=np.zeros((3,len(names)))
        if torques:
            point=np.asarray(r['surface_point_world_m']);m=current[r['owner']]
            local=(point-m[:3,3])@m[:3,:3]
            for j in range(len(names)):
                q=x[:-3].copy();q[j]+=1e-5;changed=poses(q)[r['owner']]
                jac[:,j]=(changed[:3,:3]@local+changed[:3,3]-point)/1e-5
        for angle in np.linspace(0,2*np.pi,16,endpoint=False):
            f=n+friction*(np.cos(angle)*u+np.sin(angle)*v)
            columns.append(np.r_[f,np.cross(-radius*n,f)/radius]);owners.append(i)
            if torques:joint_columns.append(-jac.T@f)
    if not columns:return contacts,None,None,None
    return contacts,np.asarray(columns).T,np.array([[float(o==i) for o in owners] for i in range(len(contacts))]),np.asarray(joint_columns).T if torques else None

def residual(x,hypothesis,support=False):
    _,gaps,overlap,records=evaluate(x)
    targets=np.array([gaps[i] for i in hypothesis])
    out=np.r_[np.minimum(gaps-.00015,0)*2000,overlap*2000,(targets-.0003)*80,(x[:-3]-base_q)*.001]
    if support:
        contacts,wrench,bounds,_=force_model(x,records)
        error=load.copy();caps=np.zeros(sum(s['side'] is not None for s in shapes))
        if wrench is not None:
            forces,_=nnls(np.vstack([wrench,np.eye(wrench.shape[1])*.01]),np.r_[load,np.zeros(wrench.shape[1])],maxiter=2000)
            error=wrench@forces-load
            for i,r in enumerate(contacts):caps[records.index(r)]=max(float(bounds[i]@forces-normal_cap),0)
        out=np.r_[out,error*.15,caps*.05]
    return out

def jacobian(fun,x):
    before=fun(x);cols=[]
    for j in range(len(x)):
        step=1e-4 if hi[j]-x[j]>=1e-4 else -min(1e-4,x[j]-lo[j])
        assert abs(step)>1e-12
        after=x.copy();after[j]+=step;cols.append((fun(after)-before)/step)
    return np.asarray(cols).T

rng=np.random.default_rng(110000+a.number)
q_seeds=[base_q,np.clip(np.zeros(len(names)),low_q,high_q),(low_q+high_q)/2]+[rng.uniform(low_q,high_q) for _ in range(5)]
q_seeds=q_seeds[:a.max_branches]
# Start above real hand support surfaces, with both single-hand and two-hand
# hypotheses permitted. This is bounded seed generation, not a contact claim.
up=np.array([0.,0.,1.])
directions=[up]+[np.array([strength*np.cos(t),strength*np.sin(t),1.])/np.sqrt(1+strength**2)
                  for strength in (.7,1.5,3.) for t in np.linspace(0,2*np.pi,8,endpoint=False)]
seeds=[]
for branch,q in enumerate(q_seeds):
    w=poses(q)
    for shape in shapes:
        if shape['side']!='right':continue
        m=w[shape['owner']]
        # Corners are only a seed envelope; exact convex distances gate the seed.
        vertices=shape['corners']@m[:3,:3].T+m[:3,3]
        for direction in directions:
            point=vertices[np.argmax(vertices@direction)]
            center=point+(radius+.0003)*direction
            x=np.r_[q,center]
            if np.any(x<=lo) or np.any(x>=hi):continue
            _,gaps,overlap,records=evaluate(x)
            if gaps.min() < -1e-7 or np.any(overlap < -1e-7):continue
            used=set();hypothesis=[]
            for r in sorted(records,key=lambda r:abs(r['gap_m'])):
                if r['side']!='right' or r['owner'] in used:continue
                used.add(r['owner']);hypothesis.append(r['shape_index'])
                if len(hypothesis)==3:break
            seeds.append((float(sum(abs(gaps[i]) for i in hypothesis)),x,hypothesis,branch))
selected=[]
for rank,x,h,branch in sorted(seeds,key=lambda row:row[0]):
    if sum(int(old[3]==branch) for old in selected)>=2:continue
    if any(old[3]==branch and np.linalg.norm(x[-3:]-old[1][-3:])<.012 for old in selected):continue
    selected.append((rank,x,h,branch))
    if len(selected)>=a.max_seeds:break
selected=[(r,x,h) for r,x,h,branch in selected]
assert selected
(a.output/'seed_hypotheses.json').write_text(json.dumps([{'rank_objective':r,'initial_vector':x.tolist(),'target_shape_indices':h} for r,x,h in selected],indent=2))
rows=[]
for seed,(_,initial,hypothesis) in enumerate(selected):
    fun=lambda x:residual(x,hypothesis,False)
    fit=least_squares(fun,np.clip(initial,lo+1e-7,hi-1e-7),jac=lambda x:jacobian(fun,x),bounds=(lo,hi),max_nfev=90,ftol=1e-7)
    world,gaps,overlap,records=evaluate(fit.x)
    if gaps.min()>=-1e-6:
        fun=lambda x:residual(x,hypothesis,True)
        fit=least_squares(fun,np.clip(fit.x,lo+1e-7,hi-1e-7),jac=lambda x:jacobian(fun,x),bounds=(lo,hi),max_nfev=50,ftol=1e-7)
        world,gaps,overlap,records=evaluate(fit.x)
    contacts,wrench,bounds,torque=force_model(fit.x,records,True)
    lp=None
    if wrench is not None:
        lp=linprog(np.ones(wrench.shape[1]),A_eq=wrench,b_eq=load,
                   A_ub=np.vstack([bounds,torque,-torque]),b_ub=np.r_[np.full(len(contacts),normal_cap),np.full(len(names)*2,torque_cap)],bounds=(0,None),method='highs')
    clear=bool(gaps.min()>=-1e-7 and np.all(overlap>=-1e-7))
    static=bool(lp is not None and lp.success)
    accepted=clear and static
    predicted_support={side:0. for side in ('left','right')}
    if static:
        normal_forces=bounds@lp.x
        for r,f in zip(contacts,normal_forces):predicted_support[r['side']]+=float(f)
    folder=a.output/f'seed_{seed}';folder.mkdir()
    record={'number':a.number,'seed':seed,'status':'INITIAL_CONTACT_GEOMETRY_AND_LIMITED_WRENCH_CANDIDATE' if accepted else 'REJECTED_INITIAL_HAND_HYPOTHESIS',
            'minimum_ball_gap_m':float(gaps.min()),'maximum_robot_clearance_penalty_m':float(-overlap.min()),
            'near_contacts':contacts,'all_hand_surface_gaps':records,'limited_static_wrench_feasible':static,
            'contact_LP_constructed':lp is not None,'contact_LP_status':str(lp.message) if lp is not None else 'NOT_CONSTRUCTED_NO_VALID_CONTACTS',
            'predicted_normal_force_by_hand_N':predicted_support,'predicted_support_hands':[s for s,f in predicted_support.items() if f>.01],
            'both_hands_support_in_static_model':all(f>.01 for f in predicted_support.values()),
            'support_is_a_static_model_prediction_not_measured_state':True,
            'fitted_contact_targets':[shapes[i]['owner'] for i in hypothesis],
            'fixed_palms_not_forced_as_simultaneous_contact_targets':True,'ball_center_world_m':fit.x[-3:].tolist(),
            'radius_m':radius,'mass_kg':mass,'source_motion_sha256':source_sha,'body_and_wrist_poses_modified':False,
            'source_arrays_or_timestamps_modified':False,'initial_fingers_are_inferred':True,'only_right_initial_finger_angles_searched':True,'left_initial_angles_unchanged':True,
            'model_assumptions':{'friction':friction,'static_force_contacts':'Right hand only; left-hand contact cannot certify force feasibility','normal_contact_cap_N':normal_cap,'joint_contact_torque_cap_Nm':torque_cap,
                                 'finger_gravity_inertia_omitted':True,'palm_and_arm_reaction_kinematic':True,
                                 'contact_skin_gap_m':.001,'all_are_diagnostic_assumptions_not_task_thresholds':True},
            'physical_success':'NOT_VALIDATED','input_small_ball_radius_m':radius,'input_small_ball_mass_kg':mass}
    (folder/'report.json').write_text(json.dumps(record,indent=2))
    adapter={'schema':'inferred-dex3-constant-v1','number':a.number,'observed':False,'source_motion_sha256':source_sha,
             'original_timestamp_sha256':hashlib.sha256(source['target_times_seconds'].tobytes()).hexdigest(),
             'finger_positions_rad':{**base[0],**dict(zip(names,fit.x[:-3].tolist()))},
             'scope':'Initial-key inference only; native source-category timing adapter and complete geometry/physics controls required before full replay',
             'source_categories_modified':False,'body_and_wrist_modified':False,'physical_success':'NOT_VALIDATED','input_small_ball_radius_m':radius,'input_small_ball_mass_kg':mass}
    (folder/'finger_adapter.json').write_text(json.dumps(adapter,indent=2))
    if accepted:
        preview=Usd.Stage.Open(stage.Flatten());author_pose(preview,{path:world[path] for path in moving_owners})
        updated=ball_pose.copy();updated[:3,3]+=fit.x[-3:]-initial_center;matrix_pose(preview.GetPrimAtPath(ball.GetPath()),updated)
        pcache=UsdGeom.XformCache()
        assert all(np.max(abs(np.asarray(pcache.GetLocalToWorldTransform(preview.GetPrimAtPath(path))).T-m))<1e-9
                   for path,m in fixed_poses.items() if path not in moving_owners)
        preview.GetRootLayer().Export(str(folder/'private_adapted_initial.usdc'))
    rows.append(record)
    (a.output/'progress.json').write_text(json.dumps({'completed_seeds':len(rows),'samples':rows,'physical_task_acceptances':0},indent=2))
    print('BIMANUAL_CANONICAL',a.number,seed,record['status'],'contacts',len(contacts),'gap',record['minimum_ball_gap_m'],flush=True)
    if accepted:break
assert all(sha(Path(path))==s for path,s in dependencies.items())
(a.output/'report.json').write_text(json.dumps({'number':a.number,'status':'FINISHED_INITIAL_BIMANUAL_HYPOTHESES_NOT_TASK_ACCEPTANCE',
    'dependencies':dependencies,'samples':rows,'input_scene_ball_mass_radius_materials_changed':False,'canonical_standard_ball_variant_not_replaced':True,'search_seed_scope':'Above actual hand-envelope support seeds with exact convex clearance gates; at most two per branch; single-hand support permitted; finite search only','source_arrays_and_timestamps_modified':False,
    'body_and_wrist_poses_modified':False,'physical_success':'NOT_VALIDATED','input_small_ball_radius_m':radius,'input_small_ball_mass_kg':mass},indent=2))
