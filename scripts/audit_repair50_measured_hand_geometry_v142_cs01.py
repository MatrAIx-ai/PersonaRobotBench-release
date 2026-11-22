"""Audit measured physical fingers/palms against reconstructed kinematic body.

This is not an all-body sensor reconstruction or initial-t0 measurement. Use
the original initial/reference audit separately. Object gaps are diagnostics;
intentional physical contact is not classified as a failed robot self-collision.
"""
from pathlib import Path
import argparse,hashlib,json,itertools
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdPhysics
from interaction_geometry import joint_graph,forward_kinematics,hand_collision_samples
from fit_sports_initial_contact import source_for
from inferred_finger_adapter import load_adapter as load_fingers
from inferred_wrist_adapter import load_adapter as load_wrists
from source_pose_sampling import between_positions,between_quaternions
from audit_initial_prop_overlaps import solid_points
from convex_signed_distance_coal import convex,distance
from sphere_convex_contact import query
from fit_racket_scene_objects import hull,depth

p=argparse.ArgumentParser()
p.add_argument('--number',type=int,choices=[606,607],required=True)
p.add_argument('--wrists',type=Path,required=True);p.add_argument('--fingers',type=Path,required=True)
p.add_argument('--trial',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();root=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
source,motion,digest=source_for(a.number)
wrists,wrecord=load_wrists(a.wrists,source,digest,a.number)
fingers,frecord=load_fingers(a.fingers,source,digest,a.number)
tracefile=a.trial/'private_object_trace.npz';resultfile=a.trial/'result.json'
initial=a.trial/'private_initial_scene.usdc';configfile=a.trial/'private_scoring_config.json'
result=json.loads(resultfile.read_text());assert result['number']==a.number
assert result['measured_trace_sha256']==sha(tracefile) and result['source_motion_sha256']==digest
assert result['source_file_unchanged'] and not result['source_keyframes_and_timestamps_edited']
expected_mode='LINEAR_POSITIONS_SLERP_ORIENTATIONS' if result['source_motion_replayed'] else 'HELD_INITIAL_CONTROL'
assert result['substep_body_interpolation']['mode']==expected_mode,'Unsupported body sampling, do not reconstruct it as linear'
assert result['hand_interpolation']=='articulated_missing_finger_adapter'
assert result['robot_mesh_collision_approximation']=='convexHull'
assert result['dynamic_finger_actuation']['actuated_hands']==['right']
assert result['dynamic_finger_actuation']['hand_mechanical_model']['mode']=='REDUCED_COORDINATE_HAND_WITH_NATIVE_EXTERNAL_WRIST_PALM_MOUNT'

assert result['inferred_finger_adapter']==frecord and result['inferred_wrist_adapter']==wrecord
assert result['objects_runtime_pose_commands']==result['external_object_forces']==result['hand_object_constraints']==0
with np.load(tracefile,allow_pickle=False) as z:trace={k:z[k].copy() for k in z.files}
times=source['target_times_seconds'];measured_t=trace['time']
assert len(measured_t)>0 and np.all(np.diff(measured_t)>0)
assert np.isclose(measured_t[-1],times[-1],atol=1e-10,rtol=0)
dynpaths=trace['dynamic_finger_body_paths'].tolist();palmpaths=trace['measured_hand_palm_paths'].tolist()
assert palmpaths==['/World/Robot/'+s+'_hand/'+s+'_hand_palm_link' for s in ('left','right')]
assert all('/right_hand/' in n for n in dynpaths)
assert len(dynpaths)==len(set(dynpaths))==8
right_palm=dynpaths.index('/World/Robot/right_hand/right_hand_palm_link')
assert np.allclose(trace['dynamic_finger_positions_m'][:,right_palm],trace['measured_hand_palm_positions_m'][:,1],rtol=0,atol=1e-7)
assert np.allclose(trace['dynamic_finger_quaternions_wxyz'][:,right_palm],trace['measured_hand_palm_quaternions_wxyz'][:,1],rtol=0,atol=1e-7)

for field in ('dynamic_finger_positions_m','dynamic_finger_quaternions_wxyz',
              'measured_hand_palm_positions_m','measured_hand_palm_quaternions_wxyz'):
    assert len(trace[field])==len(measured_t) and np.isfinite(trace[field]).all()
deps={str(f):sha(f) for f in (motion,a.wrists,a.fingers,tracefile,resultfile,initial,configfile)}
entry=next(v for v in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if v['number']==a.number)
asset=root/entry['scene']/'initial.usda';model=Usd.Stage.Open(str(asset));deps[str(asset)]=sha(asset)
spec=json.loads((asset.parent/'scene.json').read_text());_,graph=joint_graph(model)
chains={s:[j for j in graph if j[2].startswith(s+'_wrist_') or j[1].startswith('/World/Robot/'+s+'_hand/')] for s in ('left','right')}
hands={s:hand_collision_samples(model,s)[:2] for s in ('left','right')}
adjacent={frozenset([j[0],j[1]]) for j in graph}
stage=Usd.Stage.Open(str(initial));cache=UsdGeom.XformCache();shapes=[]
for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
    if not v.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(v).GetCollisionEnabledAttr().Get() is False:continue
    owner=v
    while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
    path=str(owner.GetPath());m=np.asarray(cache.GetLocalToWorldTransform(owner)).T
    points=(solid_points(v,cache)-m[:3,3])@m[:3,:3];points=points[ConvexHull(points).vertices]
    corners=np.array(list(itertools.product(*zip(points.min(0),points.max(0)))))
    side=next((s for s in ('left','right') if '/'+s+'_hand/' in path or path.startswith('/World/Robot/'+s+'_wrist_')),None)
    shapes.append(dict(path=str(v.GetPath()),owner=path,vertices=points,corners=corners,side=side,geometry=convex(points)))
assert set(dynpaths)=={s['owner'] for s in shapes if '/right_hand/' in s['owner']}
pairs=[]
for i,x in enumerate(shapes):
    for j,y in enumerate(shapes[i+1:],i+1):
        if x['owner']==y['owner'] or frozenset((x['owner'],y['owner'])) in adjacent:continue
        if not (x['side'] or y['side']):continue
        if x['side'] and x['side']==y['side']:
            is_finger=lambda s:'/'+s['side']+'_hand/' in s['owner'] and 'palm_link' not in s['owner']
            if not (is_finger(x) or is_finger(y)):continue
        pairs.append((i,j))
pair_ids=np.asarray(pairs);ids1,ids2=pair_ids.T
object_i=trace['names'].tolist().index('basketball');radius=json.loads(configfile.read_text())['ball_radius_m']
ball=stage.GetPrimAtPath('/World/Objects/basketball');sphere=next(v for v in Usd.PrimRange(ball) if v.IsA(UsdGeom.Sphere))
assert abs(UsdGeom.Sphere(sphere).GetRadiusAttr().Get()-radius)<1e-8
assert np.linalg.norm(np.asarray(cache.GetLocalToWorldTransform(sphere)).T[:3,3]-np.asarray(cache.GetLocalToWorldTransform(ball)).T[:3,3])<1e-9
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'auditor_snapshot.py').write_bytes(Path(__file__).read_bytes())
def serial(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,(tuple,list)):return [serial(v) for v in value]
    if isinstance(value,dict):return {str(k):serial(v) for k,v in value.items()}
    return value
(a.output/'canonical_joint_graph_snapshot.json').write_text(json.dumps(serial(graph),indent=2))
deps[str(asset.parent/'scene.json')]=sha(asset.parent/'scene.json')

for name in ('interaction_geometry.py','convex_signed_distance_coal.py','sphere_convex_contact.py','source_pose_sampling.py','fit_racket_scene_objects.py','audit_initial_prop_overlaps.py','inferred_finger_adapter.py','inferred_wrist_adapter.py','fit_sports_initial_contact.py'):
    helper=Path(__file__).with_name(name);deps[str(helper)]=sha(helper)
    (a.output/(name+'.snapshot')).write_bytes(helper.read_bytes())
def matrix(position,quaternion):
    m=np.eye(4);m[:3,3]=position;m[:3,:3]=Rotation.from_quat(quaternion[[1,2,3,0]]).as_matrix();return m
overlaps=[];ball_min=None
for sample,t in enumerate(measured_t):
    k=min(max(int(np.searchsorted(times,t,side='right')-1),0),len(times)-2)
    u=float(np.clip((t-times[k])/(times[k+1]-times[k]),0,1))
    if not result['source_motion_replayed']:k=0;u=0.
    pos=between_positions(source['g1_positions_m'][k],source['g1_positions_m'][k+1],u)
    quat=between_quaternions(source['g1_quaternions_wxyz'][k],source['g1_quaternions_wxyz'][k+1],u)
    body={'/World/Robot/'+n:matrix(pos[j],quat[j]) for j,n in enumerate(source['g1_link_names'])}
    refs={**spec['initial_joint_positions_rad'],
        **dict(zip(source['joint_names'],(1-u)*source['joint_positions_rad'][k]+u*source['joint_positions_rad'][k+1])),
        **{n:(1-u)*wrists[k][n]+u*wrists[k+1][n] for n in wrists[0]},
        **{n:(1-u)*fingers[k][n]+u*fingers[k+1][n] for n in fingers[0]}}
    for path,m in forward_kinematics(body['/World/Robot/pelvis'],graph,refs).items():body.setdefault(path,m)
    for side,chain in chains.items():
        elbow='/World/Robot/'+side+'_elbow_link';body.update(forward_kinematics(body[elbow],chain,refs,elbow))
    for j,side in enumerate(('left','right')):
        palm,g=hands[side]
        m=matrix(trace['measured_hand_palm_positions_m'][sample,j],trace['measured_hand_palm_quaternions_wxyz'][sample,j])
        body.update(forward_kinematics(m,g,refs,palm))
    for j,path in enumerate(dynpaths):
        body[path]=matrix(trace['dynamic_finger_positions_m'][sample,j],trace['dynamic_finger_quaternions_wxyz'][sample,j])
    vertices=[];low=[];high=[]
    for s in shapes:
        m=body[s['owner']];v=s['vertices']@m[:3,:3].T+m[:3,3];vertices.append(v);low.append(v.min(0));high.append(v.max(0))
    low=np.asarray(low);high=np.asarray(high)
    far=(np.maximum(low[ids2]-high[ids1],low[ids1]-high[ids2])>.002).any(axis=1);hits=[]
    for pindex in np.flatnonzero(~far):
        i,j=pairs[pindex];x,y=shapes[i],shapes[j]
        gap=distance(x['geometry'],body[x['owner']],y['geometry'],body[y['owner']])
        if gap>=0:continue
        interior=depth(hull(vertices[i]),hull(vertices[j]))
        if interior>.0003:hits.append(dict(a=x['path'],b=y['path'],signed_gap_m=gap,interior_radius_m=interior))
    if hits:overlaps.append(dict(sample=sample,time_s=float(t),overlaps=hits))
    center=trace['position'][sample,object_i]
    for i,s in enumerate(shapes):
        lower=float(np.linalg.norm(np.maximum(np.maximum(low[i]-center,center-high[i]),0)))-radius
        if lower>.003:continue
        gap,_,_=query(s['geometry'],body[s['owner']],radius,center)
        if ball_min is None or gap<ball_min['signed_gap_m']:
            ball_min=dict(time_s=float(t),collider=s['path'],signed_gap_m=gap,hand_collider=s['side'] is not None)
    if sample%80==0:print('ACTUAL_HAND_GEOMETRY',sample,len(measured_t),len(overlaps),flush=True)
assert all(sha(Path(p))==h for p,h in deps.items())
covered=sum(any(abs(t-v)<1e-10 for t in measured_t) for v in times)
report=dict(number=a.number,status='MEASURED_HAND_GEOMETRY_CLEAR_UNDER_EXISTING_CRITERION' if not overlaps else 'MEASURED_HAND_GEOMETRY_OVERLAPS',
    dependencies=deps,source_motion_replayed=result['source_motion_replayed'],measured_samples=len(measured_t),
    original_native_key_times_with_actual_samples=covered,native_keys=len(times),
    initial_t0_measured=False,initial_reference_geometry_audit_separate=True,
    scope='Measured right dynamic fingers/palm and independently observed left palm; other kinematic body/wrist and left-finger geometry reconstructed from the bound source and references',
    all_body_poses_independently_measured=False,
    pair_scope='Hand/body, cross-hand, and nonadjacent fingers versus same-hand fingers/palm/wrists; not all-body self-collision',
    collision_criterion='Existing robot self-collision interior-inscribed-ball radius >0.3mm; not literal zero signed penetration',
    overlap_step_count=len(overlaps),overlap_steps=overlaps,
    minimum_actual_ball_robot_gap=ball_min,ball_robot_gaps_are_contact_diagnostics_not_task_thresholds=True,
    source_arrays_or_timestamps_modified=False,source_orientation_tracking='NOT_ACCEPTED',
    physical_task_success='USE_SEPARATE_BOUND_SCORER_RESULT_NOT_THIS_GEOMETRY_AUDIT')
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ('dependencies','overlap_steps')}),flush=True)
