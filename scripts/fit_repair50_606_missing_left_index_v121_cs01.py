"""Left-index-only continuous clearance; all wrists and source body/clock frozen.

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
p.add_argument('--seed-mode',choices=['warm','prior','opposite'],required=True);p.add_argument('--start-frame',type=int,required=True);p.add_argument('--end-frame',type=int,required=True);p.add_argument('--variables',choices=['left-index','left-all'],required=True);a=p.parse_args();a.output.mkdir(exist_ok=False)
assert a.variables=='left-index' and a.number==606, 'Only two unobserved left-index channels may change on606'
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
deviation_bound=None  # Unobserved index inference uses physical joint ranges; no scoring threshold changes.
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
# All wrists and palms are immutable in this experiment. Do not impose an
# unrelated new 1mm palm buffer as an acceptance criterion.
input_paths=(source_file,a.prior,a.warm_start,a.fingers,category_state_path,category_audit_path)
input_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in input_paths}
iterations=[0]
def progress(flat):
    iterations[0]+=1
    if iterations[0]%5==0:print('INFERRED_INDEX_FIT',iterations[0],objective(flat),flush=True)
fit=minimize(objective,initial.ravel(),bounds=list(zip(lo.ravel(),hi.ravel())),
    constraints=[constraint],method='SLSQP',callback=progress,
    options=dict(maxiter=60,ftol=1e-11,eps=1e-4))
output=warm_values.copy();output[window]=fit.x.reshape(-1,DOF)
np.savez(a.output/'private_optimizer_candidate.npz',inferred_index_positions_rad=output)
max_rate=float(np.max(abs(np.diff(output,axis=0)/np.diff(times)[:,None])))
assert np.all(output>=low-1e-8) and np.all(output<=high+1e-8) and max_rate<=6+1e-8
assert np.array_equal(output[0],warm_values[0])
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in input_hashes.items())
keys=('schema','number','observed','source_motion_sha256','original_timestamp_sha256',
      'times_seconds','finger_positions_rad','finger_drive_preload_rad','dynamic_finger_hands',
      'finger_drive_gain_units','finger_drive_stiffness','finger_drive_damping','articulated_physical_hand',
      'authored_finger_contact_material','controller_profile_delta')
record={k:finger_record[k] for k in keys if k in finger_record}
values={n:[fingers[k][n] for k in range(len(times))] for n in fingers[0]}
for j,n in enumerate(NAMES):values[n]=output[:,j].tolist()
record.update(schema='inferred-dex3-native-times-v1',times_seconds=times.tolist(),finger_positions_rad=values,
    provenance='Independent missing-left-index geometry adapter on unchanged native keys; all source, wrists and other fingers preserved',
    categorical_source=dict(right_inference_parent=finger_record.get('categorical_source'),
        left_usable_categorical_observations=0,left_angles_are_inferred_not_observed=True,
        missing_right_category_policy='Carry most recent category target while rate-limited angles approach it'),
    changed_inferred_channels=NAMES,changed_native_key_window=window,
    parent_finger_adapter_sha256=hashlib.sha256(a.fingers.read_bytes()).hexdigest(),
    fixed_wrist_adapter_sha256=hashlib.sha256(a.warm_start.read_bytes()).hexdigest(),
    source_arrays_or_timestamps_modified=False,object_or_task_scores_used=False,physical_success='NOT_VALIDATED')
(a.output/'finger_adapter.json').write_text(json.dumps(record,indent=2))
(a.output/'wrist_adapter.json').write_bytes(a.warm_start.read_bytes())
validated,_=load_fingers(a.output/'finger_adapter.json',source,source_sha,a.number)
assert all(validated[k][n]==fingers[k][n] for k in range(len(times)) for n in fingers[k] if n not in NAMES)
assert all(validated[k][n]==fingers[k][n] for k in range(len(times)) if k not in window for n in fingers[k])
report=dict(number=a.number,status='INFERRED_LOCAL_CANDIDATE_COMPLETE_INDEPENDENT_FULL_AUDIT_REQUIRED',
    dependencies=input_hashes,source_motion_sha256=source_sha,
    source_clock_sha256=hashlib.sha256(times.tobytes()).hexdigest(),
    source_arrays_or_timestamps_modified=False,all_wrist_references_unchanged=True,
    changed_inferred_channels=NAMES,window=window,maximum_inferred_rate_rad_s=max_rate,
    optimizer_success=bool(fit.success),optimizer_message=str(fit.message),
    objective=objective(fit.x),full_hand_geometry='NOT_YET_AUDITED',physical_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
