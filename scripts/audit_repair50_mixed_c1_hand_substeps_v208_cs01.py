"""Audit opt-in C1 interpolation through immutable source native keys. No fit or source edits.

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
from inferred_wrist_adapter import load_adapter, NAMES, wrist_graphs, sample_wrists
from inferred_finger_adapter import sample_articulated_hands
from source_body_c1_linear_adapters_v208 import NativeBodyC1LinearAdapters as NativeJointC1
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
left_fingers=[s for s in moving if ('/left_hand/' in s['owner'] or '/right_hand/' in s['owner']) and 'palm_link' not in s['owner']]
same=[(x,y) for x in left_fingers for y in moving if x['side']==y['side'] and x['owner']!=y['owner'] and frozenset([x['owner'],y['owner']]) not in adjacent]
pairs=[(x,y) for x in moving for y in fixed if frozenset([x['owner'],y['owner']]) not in adjacent]+cross+same
pairs=list({tuple(sorted((x['path'],y['path']))):(x,y) for x,y in pairs}.values())
shape_ids={s['path']:i for i,s in enumerate(shapes)};pair_ids=np.array([(shape_ids[x['path']],shape_ids[y['path']]) for x,y in pairs]);aids,bids=pair_ids.T
times=source['target_times_seconds'];all_clock=[(0,0.,float(times[0]))]
for frame in range(len(times)-1):
    clock=float(times[frame]);end=float(times[frame+1])
    while clock<end-1e-10:
        clock+=min(1/240,end-clock);all_clock.append((frame,(clock-times[frame])/(times[frame+1]-times[frame]),clock))
# Reproduce the physical worker native link assembly verbatim in meaning.
paths=[str(v.GetPath()) for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')) if v.HasAPI(UsdPhysics.RigidBodyAPI)]
hand_graphs={side:[j for j in graph if j[1].startswith('/World/Robot/'+side+'_hand/') and (j[0].startswith('/World/Robot/'+side+'_hand/') or j[0]=='/World/Robot/'+side+'_wrist_yaw_link')] for side in ('left','right')}
li=list(source['g1_link_names']);pelvis=li.index('pelvis');frames=[]
for k in range(len(times)):
    m=np.eye(4);m[:3,3]=source['g1_positions_m'][k,pelvis];m[:3,:3]=Rotation.from_quat(source['g1_quaternions_wxyz'][k,pelvis][[1,2,3,0]]).as_matrix()
    fk=forward_kinematics(m,graph,{**spec['initial_joint_positions_rad'],**dict(zip(source['joint_names'],source['joint_positions_rad'][k])),**fingers[k]})
    corrections={}
    for j,name in enumerate(li):
        path='/World/Robot/'+name
        if path not in fk:continue
        actual=np.eye(4);actual[:3,3]=source['g1_positions_m'][k,j];actual[:3,:3]=Rotation.from_quat(source['g1_quaternions_wxyz'][k,j][[1,2,3,0]]).as_matrix()
        if name in ('left_wrist_yaw_link','right_wrist_yaw_link'):corrections[name.split('_')[0]]=actual@np.linalg.inv(fk[path])
        fk[path]=actual
    for side,correction in corrections.items():
        for path in fk:
            if '/'+side+'_hand/' in path:fk[path]=correction@fk[path]
    frames.append([fk[path] for path in paths])
frames=np.array(frames);positions=frames[:,:,:3,3].copy();quats=Rotation.from_matrix(frames[:,:,:3,:3].reshape(-1,3,3)).as_quat().reshape(len(times),len(paths),4)[:,:,[3,0,1,2]]
for k in range(len(times)):
    positions[k],quats[k]=sample_wrists(positions[k],quats[k],paths,wrist_graphs(graph),warm[k])
    positions[k],quats[k]=sample_articulated_hands(positions[k],quats[k],paths,hand_graphs,{**spec['initial_joint_positions_rad'],**fingers[k]})
sampler=NativeJointC1(source,graph,spec['initial_joint_positions_rad'],fingers,warm,paths,positions,quats)
nonwrist=[i for i,n in enumerate(source['joint_names']) if '_wrist_' not in n]
for k,t in enumerate(times):
    pp,qq=sampler.sample(float(t));assert np.array_equal(pp,positions[k]) and np.array_equal(qq,quats[k])
    assert np.array_equal(sampler.joint_values(float(t))[nonwrist],source['joint_positions_rad'][k,nonwrist])
dependencies={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (source_file,a.prior,a.warm_start,a.fingers,Path(__file__))}
import sys
for name in ('source_joint_c1_sampling','source_body_c1_linear_adapters_v208','interaction_geometry','inferred_wrist_adapter','inferred_finger_adapter','convex_signed_distance_coal','fit_racket_scene_objects','audit_initial_prop_overlaps','fit_sports_initial_contact'):
    f=Path(sys.modules[name].__file__).resolve();dependencies[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
dense_times=np.array([v[2] for v in all_clock])
max_c1_wrist_rate=float(abs(np.diff(sampler.values[:,[list(source['joint_names']).index(n) for n in NAMES]],axis=0)/np.diff(times)[:,None]).max())

audit=[];sample_times=[]
for step_index,(frame,u,t) in enumerate(all_clock):
    pos,quat=sampler.sample(float(t));body={}
    for j,path in enumerate(paths):
        m=np.eye(4);m[:3,3]=pos[j];m[:3,:3]=Rotation.from_quat(quat[j][[1,2,3,0]]).as_matrix();body[path]=m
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
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in dependencies.items())
report=dict(number=a.number,status='CLEAR_NATIVE_AND_240HZ_HAND_GEOMETRY_CANDIDATE' if not audit else 'UNRESOLVED_REPLAY_SUBSTEP_COLLISIONS',substeps_audited=len(all_clock),native_keys_covered=len(times),source_arrays_or_timestamps_modified=False,untouched_nonwrist_joints=23,interpolation='PCHIP_SOURCE_BODY23_AND_ROOT_LINEAR_INFERRED_WRISTS_AND_FINGERS',dependencies=dependencies,native_positions_quaternions_and_body23_exact=True,maximum_native_model_position_difference_m=sampler.maximum_native_model_position_difference_m,maximum_pose_calibration_m=sampler.maximum_pose_calibration_m,maximum_rotation_calibration_rad=sampler.maximum_rotation_calibration_rad,maximum_c1_wrist_substep_rate_rad_s=max_c1_wrist_rate,c1_rate_within_existing_6rad_s_cap=bool(max_c1_wrist_rate<=6+1e-8),wrist_adapter_sha256=hashlib.sha256(a.warm_start.read_bytes()).hexdigest(),finger_adapter_sha256=hashlib.sha256(a.fingers.read_bytes()).hexdigest(),source_motion_sha256=source_sha,source_clock_sha256=hashlib.sha256(times.tobytes()).hexdigest(),overlap_step_count=len(audit),overlap_steps=audit,scope='Cross-hand, hand/body and both hands nonadjacent finger links',object_contact_or_task_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='overlap_steps'}),flush=True)
