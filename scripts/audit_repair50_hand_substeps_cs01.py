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
from inferred_wrist_adapter import load_adapter, NAMES
from convex_signed_distance_coal import convex, distance
import coal
from inferred_finger_adapter import load_adapter as load_fingers

p=argparse.ArgumentParser();p.add_argument('--number',type=int,required=True)
p.add_argument('--prior',type=Path,required=True);p.add_argument('--warm-start',type=Path,required=True)
p.add_argument('--fingers',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();a.output.mkdir(exist_ok=False)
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

from source_pose_sampling import between_positions,between_quaternions
left_fingers=[s for s in moving if '/left_hand/' in s['owner'] and 'palm_link' not in s['owner']]
same=[(x,y) for x in left_fingers for y in moving if x['side']==y['side'] and x['owner']!=y['owner'] and frozenset([x['owner'],y['owner']]) not in adjacent]
pairs=[(x,y) for x in moving for y in fixed if frozenset([x['owner'],y['owner']]) not in adjacent]+cross+same
pairs=list({tuple(sorted((x['path'],y['path']))):(x,y) for x,y in pairs}.values())
shape_ids={s['path']:i for i,s in enumerate(shapes)};pair_ids=np.array([(shape_ids[x['path']],shape_ids[y['path']]) for x,y in pairs]);aids,bids=pair_ids.T
times=source['target_times_seconds'];all_clock=[(0,0.,float(times[0]))]
for frame in range(len(times)-1):
    clock=float(times[frame]);end=float(times[frame+1])
    while clock<end-1e-10:
        clock+=min(1/240,end-clock);all_clock.append((frame,(clock-times[frame])/(times[frame+1]-times[frame]),clock))
audit=[];sample_times=[]
for step_index,(frame,u,t) in enumerate(all_clock):
    body={};pos=between_positions(source['g1_positions_m'][frame],source['g1_positions_m'][frame+1],u);quat=between_quaternions(source['g1_quaternions_wxyz'][frame],source['g1_quaternions_wxyz'][frame+1],u)
    for j,name in enumerate(source['g1_link_names']):
        m=np.eye(4);m[:3,3]=pos[j];m[:3,:3]=Rotation.from_quat(quat[j][[1,2,3,0]]).as_matrix();body['/World/Robot/'+name]=m
    refs={**spec['initial_joint_positions_rad'],**dict(zip(source['joint_names'],(1-u)*source['joint_positions_rad'][frame]+u*source['joint_positions_rad'][frame+1])),**{n:(1-u)*warm[frame][n]+u*warm[frame+1][n] for n in warm[0]},**{n:(1-u)*fingers[frame][n]+u*fingers[frame+1][n] for n in fingers[0]}}
    for path,m in forward_kinematics(body['/World/Robot/pelvis'],graph,refs).items():body.setdefault(path,m)
    for side in chains:
        elbow='/World/Robot/'+side+'_elbow_link';body.update(forward_kinematics(body[elbow],chains[side],refs,elbow))
    points=[]
    for shape in shapes:
        m=body[shape['owner']];points.append(shape['vertices']@m[:3,:3].T+m[:3,3])
    lows=np.array([v.min(0) for v in points]);highs=np.array([v.max(0) for v in points]);far=(np.maximum(lows[bids]-highs[aids],lows[aids]-highs[bids])>.002).any(axis=1)
    hits=[]
    for i in np.flatnonzero(~far):
        x,y=pairs[i];gap=distance(x['coal_geometry'],body[x['owner']],y['coal_geometry'],body[y['owner']])
        if gap>=0:continue
        xv,yv=points[shape_ids[x['path']]],points[shape_ids[y['path']]];radius=depth(hull(xv),hull(yv))
        if radius>.0003:hits.append(dict(a=x['path'],b=y['path'],interior_radius_m=radius,signed_convex_gap_m=gap))
    if hits:audit.append(dict(step=step_index,time_s=t,source_frame=frame,u=float(u),overlaps=hits))
    sample_times.append(t)
    if step_index%40==0:
        progress=dict(status='RUNNING_NOT_ACCEPTED',completed_substeps=step_index+1,total_substeps=len(all_clock),steps_with_overlap=len(audit));(a.output/'progress.json').write_text(json.dumps(progress,indent=2));print('SUBSTEP_GEOMETRY',step_index+1,len(all_clock),len(audit),flush=True)
assert all(any(abs(t-v)<1e-10 for v in sample_times) for t in times)
assert hashlib.sha256(source_file.read_bytes()).hexdigest()==source_sha
report=dict(number=a.number,status='CLEAR_NATIVE_AND_240HZ_HAND_GEOMETRY_CANDIDATE' if not audit else 'UNRESOLVED_REPLAY_SUBSTEP_COLLISIONS',substeps_audited=len(all_clock),native_keys_covered=len(times),source_arrays_or_timestamps_modified=False,untouched_nonwrist_joints=23,interpolation='Exact current linear positions and SLERP quaternions, inferred wrists/fingers linear, FK from source elbow; same as physical driver',wrist_adapter_sha256=hashlib.sha256(a.warm_start.read_bytes()).hexdigest(),finger_adapter_sha256=hashlib.sha256(a.fingers.read_bytes()).hexdigest(),source_motion_sha256=source_sha,source_clock_sha256=hashlib.sha256(times.tobytes()).hexdigest(),overlap_step_count=len(audit),overlap_steps=audit,scope='Cross-hand, hand/body and all left-finger nonadjacent hand links; right same-hand intrinsic filtering not newly audited',object_contact_or_task_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='overlap_steps'}),flush=True)
