"""Inferred right-wrist-only local clearance; all fingers, source body23 and clocks frozen.
Generalized to606/607; frame0 may be fixed outside the optimization window
to retain a separately audited initial geometric preshape.

Uses an explicit source-orientation joint prior with collision-free warm start.
Objective rescaled from v172 to avoid a one-iteration no-op caused by tiny
source-prior gradients. Independent orientation and full geometry audits required.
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
def objective(flat):
    q=flat.reshape(-1,DOF);residual=np.concatenate([gaps(i,sample_values(q,i)) for i in affected])
    return float(np.sum((residual*2000)**2)+.04*np.sum((q-baseline)**2)+.0025*np.sum((q-initial)**2))/1e3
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
# Read-only diagnosis: no optimizer is called and no adapter is emitted.
fixed=[]
for i in affected:
    frame,u,t=clock_samples[i]
    influence=(1-u if frame in window else 0.)+(u if frame+1 in window else 0.)
    if influence>1e-12:continue
    values=sample_values(initial,i);poses,points=geometry(i,values);rows=[]
    for pidx in focus_indices:
        x,y=pairs[pidx];gap=distance(x['coal_geometry'],poses[x['owner']],y['coal_geometry'],poses[y['owner']]);rows.append(dict(a=x['path'],b=y['path'],gap_m=float(gap)))
    lowest=min(rows,key=lambda x:x['gap_m']);fixed.append(dict(source_frame=frame,u=float(u),time_s=float(t),optimizer_parameter_influence=float(influence),minimum_focus_gap=lowest))
assert hashlib.sha256(source_file.read_bytes()).hexdigest()==source_sha
report=dict(number=a.number,status='READ_ONLY_FIXED_OPTIMIZER_ENDPOINT_AUDIT',source_arrays_or_timestamps_modified=False,optimized=False,window=window,fixed_samples=fixed,invariant_negative_constraints=sum(x['minimum_focus_gap']['gap_m']<0 for x in fixed),physical_success='NOT_VALIDATED',interpretation='A fixed endpoint cannot be repaired by variables in this window; any negative gap remains an optimizer constraint, not a task-success threshold change')
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
