"""Inferred right-wrist-only local clearance; all fingers, source body23 and clocks frozen.
Generalized to606/607; frame0 may be fixed outside the optimization window
to retain a separately audited initial geometric preshape.

Uses tracked-source palm landmarks with a collision-free warm start.
Objective uses tracked source SO(3) error directly instead of Euler-angle
distance to another inferred adapter. No object or task goal enters the loss. Independent orientation and full geometry audits required. Adds pre-fit model,
calibration graph and helper-code binding missing from historical v288.
All geometry remains enabled. Zero signed-gap buffer is a search constraint;
the existing interior-radius acceptance criterion is unchanged. This
adapter is inferred morphology data, not an edited source or a task success.
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics
from interaction_geometry import joint_graph, forward_kinematics
from audit_initial_prop_overlaps import solid_points
from fit_racket_scene_objects import hull, depth
from fit_sports_initial_contact import source_for
from inferred_wrist_adapter import load_adapter, NAMES as ALL_NAMES
NAMES=[n for n in ALL_NAMES if n.startswith("right_")]
DOF=len(NAMES)
from convex_signed_distance_coal import convex, distance
import coal
from inferred_finger_adapter import load_adapter as load_fingers

p=argparse.ArgumentParser();p.add_argument('--number',type=int,required=True)
p.add_argument('--preflight-only',action='store_true',help='Validate runtime binding only; never run the optimizer or export an adapter')
p.add_argument('--prior',type=Path,required=True);p.add_argument('--warm-start',type=Path,required=True)
p.add_argument('--fingers',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--seed-mode',choices=['warm','prior','opposite'],required=True);p.add_argument('--start-frame',type=int,required=True);p.add_argument('--end-frame',type=int,required=True);p.add_argument('--variables',choices=['right-wrists'],required=True);a=p.parse_args();a.output.mkdir(exist_ok=False)
assert a.variables=='right-wrists' and a.number in (606,607)
code=Path(__file__).read_bytes();(a.output/'fitter_snapshot.py').write_bytes(code)
helper=Path(__file__).with_name('convex_signed_distance_coal.py').read_bytes()
(a.output/'convex_distance_helper_snapshot.py').write_bytes(helper)
for name,file in [('prior_wrist_adapter.json',a.prior),('warm_start.json',a.warm_start),('finger_adapter.json',a.fingers)]:
    (a.output/name).write_bytes(file.read_bytes())
input_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (a.prior,a.warm_start,a.fingers)}
root=Path(__file__).resolve().parents[1];source,source_file,source_sha=source_for(a.number)
prior,record=load_adapter(a.prior,source,source_sha,a.number)
warm,_=load_adapter(a.warm_start,source,source_sha,a.number)
fingers,finger_record=load_fingers(a.fingers,source,source_sha,a.number)
row=next(x for x in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==a.number)
stage=Usd.Stage.Open(str(root/row['scene']/'initial.usda'));cache=UsdGeom.XformCache()
_,graph=joint_graph(stage);spec=json.loads((root/row['scene']/'scene.json').read_text())
chains={s:[j for j in graph if j[2].startswith(s+'_wrist_') or j[1].startswith('/World/Robot/'+s+'_hand/')] for s in ('right','left')}
joints={v.GetName():UsdPhysics.RevoluteJoint(v) for v in stage.Traverse() if v.IsA(UsdPhysics.RevoluteJoint)}
wrist_names=[n for n in ALL_NAMES if n.startswith('right_')]
finger_names=sorted(n for n in fingers[0] if n.startswith('right_hand_'))
assert len(finger_names)==7
NAMES=wrist_names
DOF=len(NAMES)
for k in range(len(warm)):
    warm[k].update({n:fingers[k][n] for n in finger_names})
    prior[k].update({n:(fingers[k][n] if a.variables=='right-index' else spec['initial_joint_positions_rad'].get(n,0.)) for n in finger_names})
deviation_bound=None  # Physical wrist limits; no arbitrary band about incorrect old axes.
low,high=np.deg2rad([[joints[n].GetLowerLimitAttr().Get(),joints[n].GetUpperLimitAttr().Get()] for n in NAMES]).T
adjacent={frozenset([j[0],j[1]]) for j in graph};shapes=[]
for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
    if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:continue
    owner=prim
    while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
    m=np.asarray(cache.GetLocalToWorldTransform(owner)).T
    vertices=(solid_points(prim,cache)-m[:3,3])@m[:3,:3];vertices=vertices[ConvexHull(vertices).vertices]
    selected=np.unique(np.r_[np.linspace(0,len(vertices)-1,min(48,len(vertices))).astype(int),np.argmin(vertices,axis=0),np.argmax(vertices,axis=0)])
    side=next((s for s in ('right','left') if '/'+s+'_hand/' in str(owner.GetPath()) or str(owner.GetPath()).startswith('/World/Robot/'+s+'_wrist_')),None)
    shapes.append(dict(path=str(prim.GetPath()),owner=str(owner.GetPath()),vertices=vertices,samples=vertices[selected],planes=ConvexHull(vertices).equations,side=side))
for shape in shapes:shape['coal_geometry']=convex(shape['vertices'])
moving=[s for s in shapes if s['side']];fixed=[s for s in shapes if not s['side']]
cross=[(x,y) for x in moving for y in moving if x['side']=='right' and y['side']=='left']

from scipy.optimize import minimize,LinearConstraint
from source_pose_sampling import between_positions,between_quaternions
category_audit_path=root/'outputs/repair50_20261019/ntu3_source_hand_states_v1/report.json'
category_state_path=category_audit_path.parent/f'{a.number}_private_source_hand_states.npz'
category_binding=next(row for row in json.loads(category_audit_path.read_text())['samples'] if row['id']==a.number)
assert category_binding['baseline_motion_sha256']==source_sha
category_state_sha=hashlib.sha256(category_state_path.read_bytes()).hexdigest()
category_audit_sha=hashlib.sha256(category_audit_path.read_bytes()).hexdigest()
with np.load(category_state_path,allow_pickle=False) as states:
    assert np.array_equal(states['target_times_seconds'],source['target_times_seconds'])
    # Wrist completion is inferred even where categorical hand state is observed.
    # All inferred finger references and source categories remain frozen.
    category_usable_count=int(np.count_nonzero(states['right_usable_categorical_observation']))
times=source['target_times_seconds'];window=list(range(a.start_frame,a.end_frame+1));assert 0<=window[0]<window[-1]<len(times)
same=[(x,y) for x in moving if '/right_hand/' in x['owner'] and 'palm_link' not in x['owner'] for y in moving if x['side']==y['side'] and x['owner']!=y['owner'] and frozenset([x['owner'],y['owner']]) not in adjacent]
pairs=[(x,y) for x in moving for y in fixed if frozenset([x['owner'],y['owner']]) not in adjacent]+cross+same
pairs=list({tuple(sorted((x['path'],y['path']))):(x,y) for x,y in pairs}.values());shape_ids={shape['path']:i for i,shape in enumerate(shapes)}
pair_ids=np.array([(shape_ids[x['path']],shape_ids[y['path']]) for x,y in pairs]);aids,bids=pair_ids.T
def right_focus(s):return s['owner'].startswith('/World/Robot/right_wrist_') or s['owner']=='/World/Robot/right_hand/right_hand_palm_link'
def right_finger(s):return '/right_hand/' in s['owner'] and 'palm_link' not in s['owner']
objective_mask=np.array([(('/right_hand/right_hand_index_' in x['owner'] or '/right_hand/right_hand_index_' in y['owner']) if a.variables=='right-index' else (x['side']=='right' or y['side']=='right')) for x,y in pairs])
assert objective_mask.any()

clock_samples=[(0,0.,float(times[0]))]
for frame in range(len(times)-1):
    clock=float(times[frame]);end=float(times[frame+1])
    while clock<end-1e-10:
        clock+=min(1/240,end-clock);clock_samples.append((frame,(clock-times[frame])/(times[frame+1]-times[frame]),clock))
scenes=[]
for frame,u,t in clock_samples:
    body={};pos=between_positions(source['g1_positions_m'][frame],source['g1_positions_m'][frame+1],u);quat=between_quaternions(source['g1_quaternions_wxyz'][frame],source['g1_quaternions_wxyz'][frame+1],u)
    for j,name in enumerate(source['g1_link_names']):
        m=np.eye(4);m[:3,3]=pos[j];m[:3,:3]=Rotation.from_quat(quat[j][[1,2,3,0]]).as_matrix();body['/World/Robot/'+name]=m
    refs={**spec['initial_joint_positions_rad'],**dict(zip(source['joint_names'],(1-u)*source['joint_positions_rad'][frame]+u*source['joint_positions_rad'][frame+1])),**{n:(1-u)*fingers[frame][n]+u*fingers[frame+1][n] for n in fingers[0]},**{n:(1-u)*warm[frame][n]+u*warm[frame+1][n] for n in ALL_NAMES}}
    for path,m in forward_kinematics(body['/World/Robot/pelvis'],graph,refs).items():body.setdefault(path,m)
    scenes.append((body,refs))
def geometry(sample_index,q):
    body,refs=scenes[sample_index];poses=dict(body);values={**refs,**dict(zip(NAMES,q))}
    for side in chains:
        elbow='/World/Robot/'+side+'_elbow_link';poses.update(forward_kinematics(body[elbow],chains[side],values,elbow))
    points=[]
    for shape in shapes:
        m=poses[shape['owner']];points.append(shape['vertices']@m[:3,:3].T+m[:3,3])
    return poses,points
cache={}
def gaps(sample_index,q):
    key=np.asarray(q).tobytes();old=cache.get(sample_index)
    if old is not None and old[0]==key:return old[1]
    poses,points=geometry(sample_index,q);lo=np.array([v.min(0) for v in points]);hi=np.array([v.max(0) for v in points]);far=(np.maximum(lo[bids]-hi[aids],lo[aids]-hi[bids])>.002).any(axis=1);out=np.zeros(len(pairs))
    for i in np.flatnonzero(~far & objective_mask):
        x,y=pairs[i];out[i]=min(distance(x['coal_geometry'],poses[x['owner']],y['coal_geometry'],poses[y['owner']])-0.,0.)
    cache[sample_index]=(key,out);return out
warm_values=np.array([[warm[k][n] for n in NAMES] for k in range(len(times))]);initial=warm_values[window].copy();baseline=np.array([[prior[k][n] for n in NAMES] for k in window])
lo=np.broadcast_to(low,baseline.shape).copy();hi=np.broadcast_to(high,baseline.shape).copy()
for j,n in enumerate(NAMES):
    if n in finger_names:lo[:,j]=low[j];hi[:,j]=high[j]
for row,neighbour in [(0,window[0]-1),(-1,window[-1]+1)]:
    if not 0<=neighbour<len(times):continue
    span=6*abs(times[window[row]]-times[neighbour]);lo[row]=np.maximum(lo[row],warm_values[neighbour]-span);hi[row]=np.minimum(hi[row],warm_values[neighbour]+span)
assert np.all(lo<hi)
linear=[];limits=[]
for i in range(len(window)-1):
    for j in range(DOF):
        row=np.zeros(initial.size);row[DOF*(i+1)+j]=1;row[DOF*i+j]=-1;linear.append(row);limits.append(6*(times[window[i+1]]-times[window[i]]))
linear=np.array(linear);limits=np.array(limits);constraint=LinearConstraint(linear,-limits,limits)
affected=[i for i,(frame,u,t) in enumerate(clock_samples) if window[0]-1<=frame<=window[-1]]
def sample_values(qwindow,sample_index):
    frame,u,t=clock_samples[sample_index]
    right=qwindow[frame-window[0]] if frame in window else warm_values[frame]
    left=qwindow[frame+1-window[0]] if frame+1 in window else warm_values[frame+1]
    return (1-u)*right+u*left
# Direct source observations, not angle distance to an inferred Euler branch.
from fit_repair50_thumb_anchor_wrist_v75_cs01 import observed_frames
observer_file=Path(__import__('fit_repair50_thumb_anchor_wrist_v75_cs01').__file__).resolve()
input_hashes[str(observer_file)]=hashlib.sha256(observer_file.read_bytes()).hexdigest()
# Pin the calibration robot and all task helpers before optimization. This is
# deliberately a new version: it does not retroactively add bindings to v288.
import sys
from inferred_wrist_adapter import kinematic_signature
calibration_row=next(x for x in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==607)
current_model_row=next(x for x in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==a.number)
calibration_asset=(root/calibration_row['scene']/'initial.usda').resolve()
calibration_stage=Usd.Stage.Open(str(calibration_asset))
assert hashlib.sha256(calibration_stage.Flatten().ExportToString().encode()).hexdigest()==record['model_flattened_layer_sha256']
_,calibration_graph=joint_graph(calibration_stage)
assert kinematic_signature(graph)==kinematic_signature(calibration_graph)==record['wrist_kinematic_signature']
def graph_digest(g):
    rows=sorted([(x,y,n,j0.tolist(),j1.tolist(),axis) for x,y,n,j0,j1,axis in g],key=lambda x:x[2])
    return hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
assert graph_digest(graph)==graph_digest(calibration_graph)
for dependency in [source_file,Path(__file__),root/current_model_row['scene']/'initial.usda',root/current_model_row['scene']/'scene.json',root/'motion_player/task_models/index.json',calibration_asset,category_state_path,category_audit_path]:
    input_hashes[str(dependency.resolve())]=hashlib.sha256(dependency.read_bytes()).hexdigest()
for name in ['fit_sports_initial_contact','fit_repair50_thumb_anchor_wrist_v75_cs01','interaction_geometry','audit_initial_prop_overlaps','fit_racket_scene_objects','inferred_wrist_adapter','inferred_finger_adapter','source_pose_sampling','convex_signed_distance_coal']:
    dependency=Path(sys.modules[name].__file__).resolve()
    input_hashes[str(dependency)]=hashlib.sha256(dependency.read_bytes()).hexdigest()
runtime_manifest=dict(phase='PRE_OPTIMIZATION_BINDING_NOT_RETROACTIVE',dependencies=input_hashes,
    current_model_flattened_sha256=hashlib.sha256(stage.Flatten().ExportToString().encode()).hexdigest(),
    calibration_model_flattened_sha256=hashlib.sha256(calibration_stage.Flatten().ExportToString().encode()).hexdigest(),
    current_robot_graph_sha256=graph_digest(graph),calibration_robot_graph_sha256=graph_digest(calibration_graph),
    wrist_kinematic_signature=kinematic_signature(graph),source_arrays_or_timestamps_modified=False,
    numeric_task_thresholds_changed=False,objects_or_task_goals_in_loss=False)
(a.output/'runtime_dependency_manifest.json').write_text(json.dumps(runtime_manifest,indent=2))
if a.preflight_only:
    assert all(hashlib.sha256(Path(f).read_bytes()).hexdigest()==h for f,h in input_hashes.items())
    (a.output/'preflight_report.json').write_text(json.dumps(dict(status='PASS_RUNTIME_BINDING_PREFLIGHT_ONLY',number=a.number,optimizer_run=False,adapter_exported=False,source_arrays_or_timestamps_modified=False,manifest_sha256=hashlib.sha256((a.output/'runtime_dependency_manifest.json').read_bytes()).hexdigest()),indent=2))
    print('PASS_RUNTIME_BINDING_PREFLIGHT_ONLY',a.number,flush=True)
    raise SystemExit(0)

calibration=record['semantic_robot_palm_calibration']['right']
semantic=np.array(calibration['robot_semantic_frame_columns'])
mount=np.array(calibration['neutral_wrist_to_palm_mount_rotation'])
assert np.allclose(semantic.T@semantic,np.eye(3)) and np.linalg.det(semantic)>0
elbow_path='/World/Robot/right_elbow_link';end_path='/World/Robot/right_wrist_yaw_link'
wrist_chain=[j for j in graph if j[2] in wrist_names]
elbow_id=list(source['g1_link_names']).index('right_elbow_link')
native_source_targets={}
for k,(human,reasons) in enumerate(observed_frames(source,'right',True)):
    if human is not None and k in window:
        native_source_targets[k]=human.copy()
assert native_source_targets,'No tracked orientation evidence in fit window'

def source_orientation_loss(qwindow):
    errors=[]
    for k,human in native_source_targets.items():
        anchor=Rotation.from_quat(source['g1_quaternions_wxyz'][k,elbow_id][[1,2,3,0]]).as_matrix()
        refs=dict(zip(wrist_names,qwindow[k-window[0]]))
        actual=anchor@forward_kinematics(np.eye(4),wrist_chain,refs,elbow_path)[end_path][:3,:3]@mount@semantic
        errors.append(Rotation.from_matrix(human.T@actual).magnitude()**2)
    return float(np.sum(errors))

def objective(flat):
    q=flat.reshape(-1,DOF);residual=np.concatenate([gaps(i,sample_values(q,i)) for i in affected])
    return float(np.sum((residual*2000)**2)+.04*source_orientation_loss(q)+.0025*np.sum((q-initial)**2))/1e3
focus_mask=np.array([right_focus(x) or right_focus(y) for x,y in pairs])
focus_indices=np.flatnonzero(focus_mask)
palm_cache={}
def palm_margin(sample_index,q):
    key=np.asarray(q).tobytes()
    old=palm_cache.get(sample_index)
    if old is not None and old[0]==key:return old[1]
    poses,points=geometry(sample_index,q)
    lo=np.array([v.min(0) for v in points]);hi=np.array([v.max(0) for v in points])
    margins=[]
    for i in focus_indices:
        a,b=pair_ids[i]
        lower_bound=float(np.linalg.norm(np.maximum(np.maximum(lo[b]-hi[a],lo[a]-hi[b]),0)))
        if lower_bound>.002:
            margins.append(lower_bound-0.)
        else:
            x,y=pairs[i]
            margins.append(distance(x['coal_geometry'],poses[x['owner']],y['coal_geometry'],poses[y['owner']])-0.)
    result=float(min(margins));palm_cache[sample_index]=(key,result)
    return result

def preserve_palm_clearance(flat):
    q=flat.reshape(-1,DOF)
    return np.array([palm_margin(i,sample_values(q,i)) for i in affected])
hard_palm=dict(type='ineq',fun=preserve_palm_clearance)
iterations=[0]
def progress(flat):
    iterations[0]+=1
    if iterations[0]%5==0:
        data=dict(status='RUNNING_NOT_ACCEPTED',iterations=iterations[0],window=window,affected_substeps=len(affected),objective=objective(flat));(a.output/'progress.json').write_text(json.dumps(data,indent=2));print('CONTINUOUS_WRIST_WINDOW',iterations[0],data['objective'],flush=True)
seed=initial.copy() if a.seed_mode=='warm' else baseline.copy() if a.seed_mode=='prior' else 2*baseline-initial
seed=np.clip(seed,lo+np.minimum(1e-8,(hi-lo)/4),hi-np.minimum(1e-8,(hi-lo)/4)).ravel()
seed_projection=minimize(lambda x:float(.5*np.sum((x-seed)**2)),seed,jac=lambda x:x-seed,bounds=list(zip(lo.ravel(),hi.ravel())),constraints=[constraint],method='SLSQP',options=dict(maxiter=1000,ftol=1e-13))
assert seed_projection.success,'Initial seed projection failed; no source change'
(a.output/'seed_receipt.json').write_text(json.dumps(dict(seed_mode=a.seed_mode,source_arrays_modified=False,seed_projection_success=bool(seed_projection.success),initial_objective=objective(seed_projection.x)),indent=2))
fit=minimize(objective,seed_projection.x,bounds=list(zip(lo.ravel(),hi.ravel())),constraints=[constraint,hard_palm],method='SLSQP',callback=progress,options=dict(maxiter=30,ftol=1e-11,eps=1e-4))
# Preserve the raw inferred candidate and project numerical infeasibility only.
# This changes no archived source joints or timestamps and does not weaken 6 rad/s.
np.savez(a.output/'private_raw_optimizer_candidate.npz',wrist_positions_rad=fit.x.reshape(-1,DOF))
raw=fit.x.copy();projection=None
if np.any(abs(linear@raw)>limits+1e-10) or np.any(raw<lo.ravel()) or np.any(raw>hi.ravel()):
    projection=minimize(lambda x:float(.5*np.sum((x-raw)**2)),np.clip(raw,lo.ravel(),hi.ravel()),jac=lambda x:x-raw,bounds=list(zip(lo.ravel(),hi.ravel())),constraints=[LinearConstraint(linear,-limits+1e-9,limits-1e-9),hard_palm],method='SLSQP',options=dict(maxiter=1000,ftol=1e-13))
    fit.x=projection.x
(a.output/'feasibility_projection.json').write_text(json.dumps(dict(applied=projection is not None,success=bool(projection.success) if projection is not None else None,max_change_rad=float(np.max(abs(fit.x-raw))),rate_limit_unchanged_rad_s=6,source_keys_modified=False),indent=2))
qwindow=fit.x.reshape(-1,DOF);output=warm_values.copy();output[window]=qwindow
source_orientation_loss_before=source_orientation_loss(initial)
source_orientation_loss_after=source_orientation_loss(qwindow)
(a.output/'source_orientation_loss_receipt.json').write_text(json.dumps(dict(
    metric='Sum squared tracked source SO3 angles in radians over modified native keys',
    observed_keys=len(native_source_targets),before=source_orientation_loss_before,
    after=source_orientation_loss_after,source_orientation_improved=source_orientation_loss_after<source_orientation_loss_before,
    loss_uses_original_source_landmarks=True,loss_uses_prop_or_task_state=False,
    source_arrays_or_timestamps_changed=False,independent_whole_clip_audit_required=True),indent=2))

(a.output/'optimizer_receipt.json').write_text(json.dumps(dict(success=bool(fit.success),message=str(fit.message),iterations=int(fit.nit),finite_difference_step_rad=1e-4,objective_divisor=1e3,geometry_thresholds_unchanged=True,hard_palm_search_clearance_m=0.,finger_search_performed=False,wrist_prior_bound_rad=None,changed_channels='inferred right wrists only; all fingers frozen',seed_minimum_hard_palm_constraint=float(np.min(preserve_palm_clearance(seed_projection.x))),final_minimum_hard_palm_constraint=float(np.min(preserve_palm_clearance(fit.x))),reason='Direct tracked source SO3 orientation loss avoids Euler-prior branch errors; unchanged geometry, native times and body23',source_arrays_modified=False),indent=2))
max_rate=float(np.max(abs(np.diff(output,axis=0)/np.diff(times)[:,None])));bounds_ok=bool(np.all(fit.x>=lo.ravel()-1e-8) and np.all(fit.x<=hi.ravel()+1e-8));rate_ok=max_rate<=6+1e-8
audit=[]
for sample_index,(frame,u,t) in enumerate(clock_samples):
    q=(1-u)*output[frame]+u*output[frame+1];poses,points=geometry(sample_index,q);lows=np.array([v.min(0) for v in points]);highs=np.array([v.max(0) for v in points]);far=(np.maximum(lows[bids]-highs[aids],lows[aids]-highs[bids])>.002).any(axis=1);hits=[]
    for i in np.flatnonzero(~far):
        x,y=pairs[i];gap=distance(x['coal_geometry'],poses[x['owner']],y['coal_geometry'],poses[y['owner']])
        if gap>=0:continue
        radius=depth(hull(points[shape_ids[x['path']]]),hull(points[shape_ids[y['path']]]))
        if radius>.0003:hits.append(dict(a=x['path'],b=y['path'],interior_radius_m=radius))
    if hits:audit.append(dict(step=sample_index,source_frame=frame,u=float(u),time_s=t,overlaps=hits))
    if sample_index%80==0:print('CONTINUOUS_WINDOW_AUDIT',sample_index,len(audit),flush=True)
assert hashlib.sha256(source_file.read_bytes()).hexdigest()==source_sha
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in input_hashes.items())
assert hashlib.sha256(category_state_path.read_bytes()).hexdigest()==category_state_sha
assert hashlib.sha256(category_audit_path.read_bytes()).hexdigest()==category_audit_sha
(a.output/'categorical_source_binding.json').write_text(json.dumps(dict(source_motion_sha256=source_sha,category_state_sha256=category_state_sha,category_audit_sha256=category_audit_sha,clock_sha256=hashlib.sha256(times.tobytes()).hexdigest(),right_usable_categories_preserved=category_usable_count),indent=2))
# Store changed inferred channels only; original body arrays and clocks are never written.
if rate_ok and bounds_ok:
    if a.variables=='right-index':
        (a.output/'wrist_adapter.json').write_bytes(a.warm_start.read_bytes())
    else:
        wrist_record=json.loads(a.warm_start.read_text())
        for key in ('code_sha256','calibration','missing_observations','current_source_orientation_audit','hard_palm_clearance_scope','right_source_orientation_audit'):
            if key in wrist_record:wrist_record['wrist_bridge_parent_'+key]=wrist_record.pop(key)
        wrist_record.update(code_sha256=hashlib.sha256(code).hexdigest(),
            calibration='Independent right-wrist-only morphology fit using tracked source SO3 orientation loss; source orientation audit required',
            missing_observations='Remain missing; only inferred right wrists optimized under original clock, all fingers frozen',
            source_orientation_tracking='RECOMPUTATION_REQUIRED_NOT_ACCEPTED',
            current_adapter_pair_manifest='adapter_pair_manifest.json',
            current_fixed_finger_adapter_sha256=hashlib.sha256(a.fingers.read_bytes()).hexdigest())
        wrist_record['wrist_positions_rad'].update({n:output[:,j].tolist() for j,n in enumerate(NAMES) if n in wrist_names})
        wrist_record.update(parent_wrist_adapter_sha256=hashlib.sha256(a.warm_start.read_bytes()).hexdigest(),source_archive_modified=False,
            right_joint_clearance=dict(source_orientation_prior_sha256=input_hashes[str(a.prior)],window=window,wrist_prior_bound_rad=deviation_bound,all_fingers_frozen=True,rate_limit_rad_s=6,object_or_task_goals_used=False,physical_success='NOT_VALIDATED'))
        (a.output/'wrist_adapter.json').write_text(json.dumps(wrist_record,indent=2))
    (a.output/'finger_adapter.json').write_bytes(a.fingers.read_bytes())
    assert (a.output/'finger_adapter.json').read_bytes()==a.fingers.read_bytes()
    (a.output/'adapter_pair_manifest.json').write_text(json.dumps(dict(
        source_motion_sha256=source_sha,source_clock_sha256=hashlib.sha256(times.tobytes()).hexdigest(),
        current_wrist_adapter=dict(file='wrist_adapter.json',sha256=hashlib.sha256((a.output/'wrist_adapter.json').read_bytes()).hexdigest()),
        current_finger_adapter=dict(file='finger_adapter.json',sha256=hashlib.sha256((a.output/'finger_adapter.json').read_bytes()).hexdigest()),
        changed_inferred_channels=NAMES,all_finger_references_unchanged=True,source_arrays_and_timestamps_modified=False,
        physical_task_success='NOT_VALIDATED'),indent=2))
final_palm_margin=float(np.min(preserve_palm_clearance(fit.x)))
hard_buffer_ok=final_palm_margin>=-1e-8
report=dict(number=a.number,hard_palm_search_buffer_valid=hard_buffer_ok,minimum_palm_clearance_margin_m=final_palm_margin,hard_search_clearance_m=0.,search_buffer_is_not_task_or_geometry_acceptance_threshold=True,hard_palm_substeps_checked=len(affected),hard_palm_scope='Affected intervals only; independent full both-hand audit needed',status='CLEAR_RUNTIME_SUBSTEP_GEOMETRY_CANDIDATE' if not audit and rate_ok and bounds_ok and hard_buffer_ok else 'PARTIAL_OR_REJECTED_RUNTIME_CLEARANCE',source_arrays_or_timestamps_modified=False,untouched_nonwrist_joints=23,window=window,substeps_audited=len(clock_samples),overlap_step_count=len(audit),overlap_steps=audit,remaining_source_intervals=sorted(set(x['source_frame'] for x in audit)),bounds_valid=bounds_ok,max_inferred_wrist_rate_rad_s=max_rate,rate_valid=rate_ok,all_finger_references_unchanged=True,left_finger_references_unchanged=True,unoptimized_finger_channels_unchanged=True,left_wrist_unchanged=True,optimization_scope='right-wrists-only',wrist_prior_deviation_bound_rad=deviation_bound,all_fingers_frozen=True,audit_scope='Cross-hand, hand/body and right-hand nonadjacent fingers; independent both-hand audit still required; zero signed-gap search buffer is stricter than the unchanged0.3mm interior-radius acceptance criterion',original_clock_sha256=hashlib.sha256(times.tobytes()).hexdigest(),source_motion_sha256=source_sha,task_success='NOT_VALIDATED')
report['runtime_dependency_manifest_sha256']=hashlib.sha256((a.output/'runtime_dependency_manifest.json').read_bytes()).hexdigest();report['runtime_dependencies_verified_unchanged']=True;report['source_orientation_window_loss_improved']=source_orientation_loss_after<source_orientation_loss_before;(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='overlap_steps'}),flush=True)
