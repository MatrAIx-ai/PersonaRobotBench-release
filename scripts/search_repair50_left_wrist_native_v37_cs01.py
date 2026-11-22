"""Joint six-wrist morphology fit; immutable body, clocks and object-free objective.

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
p.add_argument('--seed-mode',choices=['warm','prior','opposite'],required=True);p.add_argument('--start-frame',type=int,required=True);p.add_argument('--end-frame',type=int,required=True);p.add_argument('--frames',type=int,nargs='+',required=True);a=p.parse_args();a.output.mkdir(exist_ok=False)
code=Path(__file__).read_bytes();(a.output/'fitter_snapshot.py').write_bytes(code)
helper=Path(__file__).with_name('convex_signed_distance_coal.py').read_bytes()
(a.output/'convex_distance_helper_snapshot.py').write_bytes(helper)
for name,file in [('prior_wrist_adapter.json',a.prior),('warm_start.json',a.warm_start),('finger_adapter.json',a.fingers)]:
    (a.output/name).write_bytes(file.read_bytes())
root=Path(__file__).resolve().parents[1];source,source_file,source_sha=source_for(a.number)
prior,record=load_adapter(a.prior,source,source_sha,a.number)
warm,_=load_adapter(a.warm_start,source,source_sha,a.number)
fingers,_=load_fingers(a.fingers,source,source_sha,a.number)
row=next(x for x in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==a.number)
stage=Usd.Stage.Open(str(root/row['scene']/'initial.usda'));cache=UsdGeom.XformCache()
_,graph=joint_graph(stage);spec=json.loads((root/row['scene']/'scene.json').read_text())
chains={s:[j for j in graph if j[2].startswith(s+'_wrist_') or j[1].startswith('/World/Robot/'+s+'_hand/')] for s in ('left','right')}
joints={v.GetName():UsdPhysics.RevoluteJoint(v) for v in stage.Traverse() if v.IsA(UsdPhysics.RevoluteJoint)}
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
times=source['target_times_seconds'];window=list(range(a.start_frame,a.end_frame+1));assert 0<=window[0]<window[-1]<len(times)
same=[(x,y) for x in moving if '/left_hand/' in x['owner'] and 'palm_link' not in x['owner'] for y in moving if x['side']==y['side'] and x['owner']!=y['owner'] and frozenset([x['owner'],y['owner']]) not in adjacent]
pairs=[(x,y) for x in moving for y in fixed if frozenset([x['owner'],y['owner']]) not in adjacent]+cross+same
pairs=list({tuple(sorted((x['path'],y['path']))):(x,y) for x,y in pairs}.values());shape_ids={shape['path']:i for i,shape in enumerate(shapes)}
pair_ids=np.array([(shape_ids[x['path']],shape_ids[y['path']]) for x,y in pairs]);aids,bids=pair_ids.T
def left_focus(s):return s['owner'].startswith('/World/Robot/left_wrist_') or s['owner']=='/World/Robot/left_hand/left_hand_palm_link'
def left_finger(s):return '/left_hand/' in s['owner'] and 'palm_link' not in s['owner']
objective_mask=np.array([(left_focus(x) and not left_finger(y)) or (left_focus(y) and not left_finger(x)) for x,y in pairs])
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

from scipy.optimize import differential_evolution
rows=[]
for frame in a.frames:
    sample=min(range(len(clock_samples)),key=lambda i:abs(clock_samples[i][2]-times[frame]))
    assert abs(clock_samples[sample][2]-times[frame])<1e-9
    baseline=np.array([prior[frame][n] for n in NAMES]);lo=np.maximum(low,baseline-.7);hi=np.minimum(high,baseline+.7)
    start=np.clip(np.array([warm[frame][n] for n in NAMES]),lo,hi)
    def objective(q):return float(np.sum((gaps(sample,q)[objective_mask]*1000)**2))
    candidates=[(objective(start),start,'warm')]
    for seed in [123+frame,456+frame]:
        fit=differential_evolution(objective,list(zip(lo,hi)),maxiter=60,popsize=10,seed=seed,polish=True,tol=1e-7,atol=1e-12,workers=1)
        candidates.append((float(fit.fun),fit.x.copy(),'DE_seed'+str(seed)))
        print('NATIVE_FOCUS_SEARCH',frame,seed,float(fit.fun),flush=True)
    value,q,label=min(candidates,key=lambda x:x[0]);residual=gaps(sample,q)[objective_mask]
    info=dict(frame=frame,time_s=float(times[frame]),best_seed=label,objective_mm_squared=value,
              focused_residual_count=int(np.count_nonzero(residual)),
              capped_minimum_focused_clearance_m=float(np.min(residual)+.001),
              inferred_left_wrist_values=dict(zip(NAMES,map(float,q))),
              unchanged_prior_deviation_bound_rad=.7,unchanged_native_fingers=True,
              native_only_not_a_continuous_or_rate_feasible_adapter=True,task_success='NOT_VALIDATED')
    rows.append(info);(a.output/'progress.json').write_text(json.dumps(rows,indent=2));print(json.dumps(info),flush=True)
assert hashlib.sha256(source_file.read_bytes()).hexdigest()==source_sha
(a.output/'report.json').write_text(json.dumps(dict(status='BOUNDED_NATIVE_NECESSARY_CLEARANCE_SEARCH_ONLY',number=a.number,
   source_motion_sha256=source_sha,source_arrays_or_timestamps_modified=False,untouched_nonwrist_joints=23,
   source_prior_deviation_bound_rad=.7,full_joint_mechanical_limits_preserved=True,
   no_source_rate_or_semantic_acceptance_claim=True,physical_task_success='NOT_VALIDATED',samples=rows),indent=2))
