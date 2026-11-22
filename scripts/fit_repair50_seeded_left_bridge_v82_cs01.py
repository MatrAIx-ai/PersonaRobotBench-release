"""Full-hardware-range inferred left-hand bridge; source body23/clock immutable; no task goals.

Hands must be solved together when each is an obstacle for the other. This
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
NAMES=[n for n in ALL_NAMES if n.startswith("left_")]
DOF=len(NAMES)
from convex_signed_distance_coal import convex, distance
import coal
from inferred_finger_adapter import load_adapter as load_fingers

p=argparse.ArgumentParser();p.add_argument('--number',type=int,required=True)
p.add_argument('--prior',type=Path,required=True);p.add_argument('--warm-start',type=Path,required=True)
p.add_argument('--fingers',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--static-seed',type=Path,required=True)
p.add_argument('--seed-mode',choices=['warm','prior','opposite'],required=True);p.add_argument('--start-frame',type=int,required=True);p.add_argument('--end-frame',type=int,required=True);p.add_argument('--variables',choices=['left-index','left-all'],required=True);a=p.parse_args();a.output.mkdir(exist_ok=False)
assert a.variables=='left-all' and a.number==607, 'This inferred-only variant is restricted to607 left-all'
code=Path(__file__).read_bytes();(a.output/'fitter_snapshot.py').write_bytes(code)
helper=Path(__file__).with_name('convex_signed_distance_coal.py').read_bytes()
(a.output/'convex_distance_helper_snapshot.py').write_bytes(helper)
for name,file in [('prior_wrist_adapter.json',a.prior),('warm_start.json',a.warm_start),('finger_adapter.json',a.fingers)]:
    (a.output/name).write_bytes(file.read_bytes())
root=Path(__file__).resolve().parents[1];source,source_file,source_sha=source_for(a.number)
prior,record=load_adapter(a.prior,source,source_sha,a.number)
warm,_=load_adapter(a.warm_start,source,source_sha,a.number)
fingers,finger_record=load_fingers(a.fingers,source,source_sha,a.number)
row=next(x for x in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==a.number)
stage=Usd.Stage.Open(str(root/row['scene']/'initial.usda'));cache=UsdGeom.XformCache()
_,graph=joint_graph(stage);spec=json.loads((root/row['scene']/'scene.json').read_text())
chains={s:[j for j in graph if j[2].startswith(s+'_wrist_') or j[1].startswith('/World/Robot/'+s+'_hand/')] for s in ('left','right')}
joints={v.GetName():UsdPhysics.RevoluteJoint(v) for v in stage.Traverse() if v.IsA(UsdPhysics.RevoluteJoint)}
wrist_names=[n for n in ALL_NAMES if n.startswith('left_')]
finger_names=sorted(n for n in fingers[0] if n.startswith('left_hand_'))
assert len(finger_names)==7
NAMES=['left_hand_index_0_joint','left_hand_index_1_joint'] if a.variables=='left-index' else wrist_names+finger_names
DOF=len(NAMES)
for k in range(len(warm)):
    warm[k].update({n:fingers[k][n] for n in finger_names})
    prior[k].update({n:(fingers[k][n] if a.variables=='left-index' else spec['initial_joint_positions_rad'].get(n,0.)) for n in finger_names})
deviation_bound=None  # Old .7 band was centered on the incorrectly calibrated semantic axis.
low,high=np.deg2rad([[joints[n].GetLowerLimitAttr().Get(),joints[n].GetUpperLimitAttr().Get()] for n in NAMES]).T
adjacent={frozenset([j[0],j[1]]) for j in graph};shapes=[]
for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
    if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:continue
    owner=prim
    while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
    m=np.asarray(cache.GetLocalToWorldTransform(owner)).T
    vertices=(solid_points(prim,cache)-m[:3,3])@m[:3,:3];vertices=vertices[ConvexHull(vertices).vertices]
    selected=np.unique(np.r_[np.linspace(0,len(vertices)-1,min(48,len(vertices))).astype(int),np.argmin(vertices,axis=0),np.argmax(vertices,axis=0)])
    side=next((s for s in ('left','right') if '/'+s+'_hand/' in str(owner.GetPath()) or str(owner.GetPath()).startswith('/World/Robot/'+s+'_wrist_')),None)
    shapes.append(dict(path=str(prim.GetPath()),owner=str(owner.GetPath()),vertices=vertices,samples=vertices[selected],planes=ConvexHull(vertices).equations,side=side))
for shape in shapes:shape['coal_geometry']=convex(shape['vertices'])
moving=[s for s in shapes if s['side']];fixed=[s for s in shapes if not s['side']]
cross=[(x,y) for x in moving for y in moving if x['side']=='left' and y['side']=='right']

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
    assert not np.any(states['left_usable_categorical_observation'])
times=source['target_times_seconds'];window=list(range(a.start_frame,a.end_frame+1));assert 0<=window[0]<window[-1]<len(times)
same=[(x,y) for x in moving if '/left_hand/' in x['owner'] and 'palm_link' not in x['owner'] for y in moving if x['side']==y['side'] and x['owner']!=y['owner'] and frozenset([x['owner'],y['owner']]) not in adjacent]
pairs=[(x,y) for x in moving for y in fixed if frozenset([x['owner'],y['owner']]) not in adjacent]+cross+same
pairs=list({tuple(sorted((x['path'],y['path']))):(x,y) for x,y in pairs}.values());shape_ids={shape['path']:i for i,shape in enumerate(shapes)}
pair_ids=np.array([(shape_ids[x['path']],shape_ids[y['path']]) for x,y in pairs]);aids,bids=pair_ids.T
def left_focus(s):return s['owner'].startswith('/World/Robot/left_wrist_') or s['owner']=='/World/Robot/left_hand/left_hand_palm_link'
def left_finger(s):return '/left_hand/' in s['owner'] and 'palm_link' not in s['owner']
objective_mask=np.array([(('/left_hand/left_hand_index_' in x['owner'] or '/left_hand/left_hand_index_' in y['owner']) if a.variables=='left-index' else (x['side']=='left' or y['side']=='left')) for x,y in pairs])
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
        x,y=pairs[i];out[i]=min(distance(x['coal_geometry'],poses[x['owner']],y['coal_geometry'],poses[y['owner']])-.001,0.)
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
    left=qwindow[frame-window[0]] if frame in window else warm_values[frame]
    right=qwindow[frame+1-window[0]] if frame+1 in window else warm_values[frame+1]
    return (1-u)*left+u*right
def objective(flat):
    q=flat.reshape(-1,DOF);residual=np.concatenate([gaps(i,sample_values(q,i)) for i in affected])
    return float(np.sum((residual*2000)**2)+.04*np.sum((q-baseline)**2)+.0025*np.sum((q-initial)**2))/1e6
focus_mask=np.array([left_focus(x) or left_focus(y) for x,y in pairs])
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
            margins.append(lower_bound-.001)
        else:
            x,y=pairs[i]
            margins.append(distance(x['coal_geometry'],poses[x['owner']],y['coal_geometry'],poses[y['owner']])-.001)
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
static_seed_sha=hashlib.sha256(a.static_seed.read_bytes()).hexdigest()
static_record=json.loads(a.static_seed.read_text())
assert static_record['number']==a.number and static_record['source_motion_sha256']==source_sha
assert static_record['clock_sha256']==hashlib.sha256(times.tobytes()).hexdigest()
assert static_record['fixed_wrist_adapter_sha256']==hashlib.sha256(a.warm_start.read_bytes()).hexdigest()
assert static_record['parent_finger_adapter_sha256']==hashlib.sha256(a.fingers.read_bytes()).hexdigest()
seed=initial.copy()
keys=[window[0]];deltas=[np.zeros(DOF)]
for row in static_record['frames']:
    k=row['frame']
    if not window[0]<k<window[-1]:continue
    values=row['independent_static_left_wrist_and_finger_positions_rad']
    keys.append(k);deltas.append(np.array([values[n]-warm_values[k,j] for j,n in enumerate(NAMES)]))
keys.append(window[-1]);deltas.append(np.zeros(DOF))
order=np.argsort(keys);keys=np.asarray(keys)[order];deltas=np.asarray(deltas)[order]
for j in range(DOF):seed[:,j]+=np.interp(times[window],times[keys],deltas[:,j])
(a.output/'static_seed_diagnostic.json').write_bytes(a.static_seed.read_bytes())
seed=np.clip(seed,lo+np.minimum(1e-8,(hi-lo)/4),hi-np.minimum(1e-8,(hi-lo)/4)).ravel()
seed_projection=minimize(lambda x:float(.5*np.sum((x-seed)**2)),seed,jac=lambda x:x-seed,bounds=list(zip(lo.ravel(),hi.ravel())),constraints=[constraint],method='SLSQP',options=dict(maxiter=1000,ftol=1e-13))
assert seed_projection.success,'Initial seed projection failed; no source change'
(a.output/'seed_receipt.json').write_text(json.dumps(dict(seed_mode=a.seed_mode,source_arrays_modified=False,seed_projection_success=bool(seed_projection.success),initial_objective=objective(seed_projection.x)),indent=2))
fit=minimize(objective,seed_projection.x,bounds=list(zip(lo.ravel(),hi.ravel())),constraints=[constraint,hard_palm],method='SLSQP',callback=progress,options=dict(maxiter=100,ftol=1e-8,eps=1e-4))
# Preserve the raw inferred candidate and project numerical infeasibility only.
# This changes no archived source joints or timestamps and does not weaken 6 rad/s.
np.savez(a.output/'private_raw_optimizer_candidate.npz',wrist_positions_rad=fit.x.reshape(-1,DOF))
raw=fit.x.copy();projection=None
if np.any(abs(linear@raw)>limits+1e-10) or np.any(raw<lo.ravel()) or np.any(raw>hi.ravel()):
    projection=minimize(lambda x:float(.5*np.sum((x-raw)**2)),np.clip(raw,lo.ravel(),hi.ravel()),jac=lambda x:x-raw,bounds=list(zip(lo.ravel(),hi.ravel())),constraints=[LinearConstraint(linear,-limits+1e-9,limits-1e-9),hard_palm],method='SLSQP',options=dict(maxiter=1000,ftol=1e-13))
    fit.x=projection.x
(a.output/'feasibility_projection.json').write_text(json.dumps(dict(applied=projection is not None,success=bool(projection.success) if projection is not None else None,max_change_rad=float(np.max(abs(fit.x-raw))),rate_limit_unchanged_rad_s=6,source_keys_modified=False),indent=2))
qwindow=fit.x.reshape(-1,DOF);output=warm_values.copy();output[window]=qwindow
(a.output/'optimizer_receipt.json').write_text(json.dumps(dict(success=bool(fit.success),message=str(fit.message),iterations=int(fit.nit),finite_difference_step_rad=1e-4,objective_divisor=1e6,geometry_thresholds_unchanged=True,hard_palm_search_clearance_m=.001,unobserved_finger_search_bounds='configured physical joint limits',wrist_prior_bound_rad=None,wrist_search_bounds='physical joint limits; old semantic-axis centered .7 band removed from search only; no criterion or rate changes',seed_minimum_hard_palm_constraint=float(np.min(preserve_palm_clearance(seed_projection.x))),final_minimum_hard_palm_constraint=float(np.min(preserve_palm_clearance(fit.x))),reason='Resolve geometric derivatives above default GJK distance tolerance; unchanged geometry thresholds, native key times and source body',source_arrays_modified=False),indent=2))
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
assert hashlib.sha256(a.static_seed.read_bytes()).hexdigest()==static_seed_sha
assert hashlib.sha256(category_state_path.read_bytes()).hexdigest()==category_state_sha
assert hashlib.sha256(category_audit_path.read_bytes()).hexdigest()==category_audit_sha
(a.output/'categorical_source_binding.json').write_text(json.dumps(dict(source_motion_sha256=source_sha,category_state_sha256=category_state_sha,category_audit_sha256=category_audit_sha,clock_sha256=hashlib.sha256(times.tobytes()).hexdigest(),left_usable_categories=0),indent=2))
# Store changed inferred channels only; original body arrays and clocks are never written.
if rate_ok and bounds_ok:
    if a.variables=='left-index':
        (a.output/'wrist_adapter.json').write_bytes(a.warm_start.read_bytes())
    else:
        wrist_record=json.loads(a.warm_start.read_text())
        for key in ('audit','temporal_source_orientation_audit'):
            if key in wrist_record:wrist_record['parent_'+key]=wrist_record.pop(key)
        if 'semantic_robot_palm_calibration' in wrist_record:
            wrist_record['parent_semantic_robot_palm_calibration']=wrist_record.pop('semantic_robot_palm_calibration')
        wrist_record['semantic_prior_calibration']=record['semantic_robot_palm_calibration']
        wrist_record['semantic_prior_adapter_sha256']=hashlib.sha256(a.prior.read_bytes()).hexdigest()
        wrist_record['orientation_mode']='GEOMETRIC_LEFT_BRIDGE_WITH_SOURCE_ONLY_TEMPORAL_JOINT_PRIOR'
        wrist_record['source_orientation_tracking']='RECOMPUTATION_REQUIRED_AFTER_GEOMETRY_INFERENCE'
        wrist_record['wrist_positions_rad'].update({n:output[:,j].tolist() for j,n in enumerate(NAMES) if n in wrist_names})
        wrist_record.update(parent_wrist_adapter_sha256=hashlib.sha256(a.warm_start.read_bytes()).hexdigest(),source_archive_modified=False,
            left_joint_clearance=dict(window=window,wrist_prior_bound_rad=deviation_bound,unobserved_fingers_use_configured_joint_limits=True,rate_limit_rad_s=6,object_or_task_goals_used=False,physical_success='NOT_VALIDATED'))
        (a.output/'wrist_adapter.json').write_text(json.dumps(wrist_record,indent=2))
    final_fingers={n:[float(fingers[k][n]) for k in range(len(times))] for n in fingers[0]}
    for j,n in enumerate(NAMES):
        if n in finger_names:final_fingers[n]=output[:,j].tolist()
    assert all(final_fingers[n]==[float(fingers[k][n]) for k in range(len(times))] for n in fingers[0] if n.startswith('right_'))
    finger_record.update(finger_positions_rad=final_fingers,schema='inferred-dex3-native-times-v1',times_seconds=times.tolist(),source_left_native_references_preserved=False,source_left_unoptimized_channels_preserved=True,modified_inferred_finger_channels=[n for n in NAMES if n in finger_names],
        local_geometry_completion=dict(window=window,variables=NAMES,wrist_prior_bound_rad=deviation_bound,unobserved_fingers_use_configured_joint_limits=True,rate_limit_rad_s=6,
                                      parent_finger_sha256=hashlib.sha256(a.fingers.read_bytes()).hexdigest(),object_or_task_goals_used=False),
        source_archive_modified=False,physical_success='NOT_VALIDATED')
    (a.output/'finger_adapter.json').write_text(json.dumps(finger_record,indent=2))
final_palm_margin=float(np.min(preserve_palm_clearance(fit.x)))
hard_buffer_ok=final_palm_margin>=-1e-8
report=dict(number=a.number,hard_palm_search_buffer_valid=hard_buffer_ok,minimum_palm_clearance_margin_m=final_palm_margin,hard_search_clearance_m=.001,status='CLEAR_RUNTIME_SUBSTEP_GEOMETRY_CANDIDATE' if not audit and rate_ok and bounds_ok and hard_buffer_ok else 'PARTIAL_OR_REJECTED_RUNTIME_CLEARANCE',source_arrays_or_timestamps_modified=False,untouched_nonwrist_joints=23,window=window,substeps_audited=len(clock_samples),overlap_step_count=len(audit),overlap_steps=audit,remaining_source_intervals=sorted(set(x['source_frame'] for x in audit)),bounds_valid=bounds_ok,max_inferred_wrist_rate_rad_s=max_rate,rate_valid=rate_ok,right_finger_references_unchanged=True,unoptimized_finger_channels_unchanged=True,holding_right_wrist_unchanged=True,optimization_scope=a.variables,wrist_prior_deviation_bound_rad=deviation_bound,wrist_search_bounds='physical joint limits',source_orientation_tracking='RECOMPUTATION_REQUIRED',static_seed_sha256=static_seed_sha,unobserved_fingers_use_configured_joint_limits=True,audit_scope='Cross-hand, hand/body and left-hand nonadjacent fingers; independent both-hand audit still required',original_clock_sha256=hashlib.sha256(times.tobytes()).hexdigest(),source_motion_sha256=source_sha,task_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='overlap_steps'}),flush=True)
