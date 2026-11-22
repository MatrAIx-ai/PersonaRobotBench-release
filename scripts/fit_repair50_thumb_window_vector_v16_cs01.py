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
p.add_argument('--fingers',type=Path,required=True);p.add_argument('--finger-warm-start',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();a.output.mkdir(exist_ok=False)
code=Path(__file__).read_bytes();(a.output/'fitter_snapshot.py').write_bytes(code)
helper=Path(__file__).with_name('convex_signed_distance_coal.py').read_bytes()
(a.output/'convex_distance_helper_snapshot.py').write_bytes(helper)
for name,file in [('prior_wrist_adapter.json',a.prior),('warm_start.json',a.warm_start),('finger_adapter.json',a.fingers)]:
    (a.output/name).write_bytes(file.read_bytes())
root=Path(__file__).resolve().parents[1];source,source_file,source_sha=source_for(a.number)
prior,record=load_adapter(a.prior,source,source_sha,a.number)
warm,_=load_adapter(a.warm_start,source,source_sha,a.number)
fingers,finger_record=load_fingers(a.fingers,source,source_sha,a.number)
finger_warm,_=load_fingers(a.finger_warm_start,source,source_sha,a.number)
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
times=source['target_times_seconds'];window=list(range(57,62))
names=['left_hand_thumb_'+str(j)+'_joint' for j in range(3)]
jlo,jhi=np.deg2rad([[joints[n].GetLowerLimitAttr().Get(),joints[n].GetUpperLimitAttr().Get()] for n in names]).T
thumbs=[s for s in moving if '/left_hand/left_hand_thumb_' in s['owner']]
same=[(x,y) for x in thumbs for y in moving if x['owner']!=y['owner'] and frozenset([x['owner'],y['owner']]) not in adjacent]
scenes=[]
for k,t in enumerate(times):
    body={}
    for j,name in enumerate(source['g1_link_names']):
        m=np.eye(4);m[:3,:3]=Rotation.from_quat(source['g1_quaternions_wxyz'][k,j][[1,2,3,0]]).as_matrix();m[:3,3]=source['g1_positions_m'][k,j];body['/World/Robot/'+name]=m
    refs={**spec['initial_joint_positions_rad'],**dict(zip(source['joint_names'],source['joint_positions_rad'][k])),**finger_warm[k],**warm[k]}
    for name,m in forward_kinematics(body['/World/Robot/pelvis'],graph,refs).items():body.setdefault(name,m)
    anchors={s:body['/World/Robot/'+s+'_elbow_link'] for s in chains}
    nearby=[]
    for shape in fixed:
        m=body[shape['owner']];v=shape['vertices']@m[:3,:3].T+m[:3,3]
        if min(np.linalg.norm(np.maximum(np.maximum(v.min(0)-anchor[:3,3],anchor[:3,3]-v.max(0)),0)) for anchor in anchors.values())<.45:nearby.append(shape)
    pairs=[(x,y) for x in moving for y in nearby if frozenset([x['owner'],y['owner']]) not in adjacent]+cross+same
    unique={tuple(sorted((x['path'],y['path']))):(x,y) for x,y in pairs}
    scenes.append((body,refs,anchors,list(unique.values())))
def geometry(k,q):
    body,refs,anchors,pairs=scenes[k];poses=dict(body);joint_values={**refs,**dict(zip(names,q))}
    for side in chains:
        elbow='/World/Robot/'+side+'_elbow_link';poses.update(forward_kinematics(anchors[side],chains[side],joint_values,elbow))
    used={shape['path']:shape for pair in pairs for shape in pair};points={}
    for path,shape in used.items():
        m=poses[shape['owner']];points[path]=shape['vertices']@m[:3,:3].T+m[:3,3]
    return poses,points,pairs
gap_cache={}
def gaps(k,q):
    key=np.asarray(q).tobytes()
    old=gap_cache.get(k)
    if old is not None and old[0]==key:return old[1]
    poses,points,pairs=geometry(k,q);paths=list(points);lookup={path:i for i,path in enumerate(paths)}
    lo=np.array([points[path].min(0) for path in paths]);hi=np.array([points[path].max(0) for path in paths])
    pair_ids=np.array([(lookup[x['path']],lookup[y['path']]) for x,y in pairs],dtype=int);aids,bids=pair_ids.T
    far=(np.maximum(lo[bids]-hi[aids],lo[aids]-hi[bids])>.002).any(axis=1)
    values=np.zeros(len(pairs))
    for i in np.flatnonzero(~far):
        x,y=pairs[i];values[i]=min(distance(x['coal_geometry'],poses[x['owner']],y['coal_geometry'],poses[y['owner']])-.001,0.)
    gap_cache[k]=(key,values)
    return values
baseline=np.array([[fingers[k][n] for n in names] for k in window]);initial=np.array([[finger_warm[k][n] for n in names] for k in window])
lo=np.maximum(jlo[None,:],baseline-.7);hi=np.minimum(jhi[None,:],baseline+.7)
for row,neighbour in [(0,window[0]-1),(-1,window[-1]+1)]:
    span=6*abs(times[window[row]]-times[neighbour]);q=np.array([finger_warm[neighbour][n] for n in names]);lo[row]=np.maximum(lo[row],q-span);hi[row]=np.minimum(hi[row],q+span)
assert np.all(lo<hi)
linear=[];limits=[]
for i in range(len(window)-1):
    for j in range(3):
        row=np.zeros(initial.size);row[3*(i+1)+j]=1;row[3*i+j]=-1;linear.append(row);limits.append(6*(times[window[i+1]]-times[window[i]]))
constraint=LinearConstraint(np.array(linear),-np.array(limits),np.array(limits))
def objective(flat):
    q=flat.reshape(-1,3);collision=np.concatenate([gaps(k,row) for k,row in zip(window,q)])
    return float(np.sum((2000*collision)**2)+.04*np.sum((q-baseline)**2))
fits=[];iteration=[0]
def progress(x):
    iteration[0]+=1
    if iteration[0]%5==0:
        data=dict(status='RUNNING_NOT_ACCEPTED',seed=len(fits),total_solver_iterations=iteration[0],objective=objective(x),source_arrays_or_timestamps_modified=False)
        (a.output/'progress.json').write_text(json.dumps(data,indent=2));print('WINDOW_ITERATION',iteration[0],data['objective'],flush=True)
for seed in [initial,baseline]:
    fit=minimize(objective,np.clip(seed,lo+1e-8,hi-1e-8).ravel(),bounds=list(zip(lo.ravel(),hi.ravel())),constraints=[constraint],method='SLSQP',callback=progress,options=dict(maxiter=120,ftol=1e-9,eps=1e-6))
    fits.append(fit);print('WINDOW_FIT',fit.success,fit.fun,fit.message,flush=True)
def feasible(fit):
    return bool(np.all(abs(np.array(linear)@fit.x)<=np.array(limits)+1e-8))
valid=[fit for fit in fits if feasible(fit)];assert valid,'No rate-feasible window candidate'
fit=min(valid,key=lambda item:item.fun);qwindow=fit.x.reshape(-1,3)
output=[dict(q) for q in finger_warm]
for k,q in zip(window,qwindow):output[k].update(dict(zip(names,map(float,q))))
audit=[]
for k in range(len(times)):
    q=np.array([output[k][n] for n in names]);poses,points,pairs=geometry(k,q);hits=[]
    for x,y in pairs:
        xv,yv=points[x['path']],points[y['path']]
        if (np.minimum(xv.max(0),yv.max(0))-np.maximum(xv.min(0),yv.min(0))<=0).any():continue
        radius=depth(hull(xv),hull(yv))
        if radius>.0003:hits.append(dict(hand=x['path'],other=y['path'],interior_radius_m=radius))
    audit.append(dict(frame=k,exact_convex_overlaps=hits))
    if k%10==0:print('WINDOW_AUDIT',k,len(hits),flush=True)
right_unchanged=all(output[k][n]==fingers[k][n] for k in range(len(times)) for n in fingers[k] if n.startswith('right_'));assert right_unchanged
max_rate=max(float(np.max(abs(np.diff([q[n] for q in output])/np.diff(times)))) for n in output[0]);assert max_rate<=6+1e-8
record=finger_record.copy();record.update(schema='inferred-dex3-native-times-v1',times_seconds=times.tolist(),finger_positions_rad={n:[q[n] for q in output] for n in output[0]},provenance='Independent left finger geometry projection with joint window57–61 thumb preparation; source right categories unchanged, fixed body23 and six inferred wrists; no objects/task goals',source_archive_modified=False,task_goals_used=False,clearance_projection=dict(frames=audit,window=window,rate_limit_rad_s=6,max_delta_from_category_reference_per_thumb_axis_rad=.7),parent_finger_adapter_sha256=hashlib.sha256(a.fingers.read_bytes()).hexdigest(),warm_finger_adapter_sha256=hashlib.sha256(a.finger_warm_start.read_bytes()).hexdigest(),fixed_wrist_adapter_sha256=hashlib.sha256(a.warm_start.read_bytes()).hexdigest())
(a.output/'finger_adapter.json').write_text(json.dumps(record,indent=2))
report=dict(number=a.number,frames=len(times),frames_with_overlap=sum(bool(x['exact_convex_overlaps']) for x in audit),status='CLEAR_NATIVE_FRAME_HAND_GEOMETRY_CANDIDATE' if not any(x['exact_convex_overlaps'] for x in audit) else 'UNRESOLVED_NATIVE_FRAME_COLLISIONS',max_inferred_finger_rate_rad_s=max_rate,source_right_categories_unchanged=right_unchanged,source_arrays_or_timestamps_modified=False,untouched_nonwrist_joints=23,inferred_wrist_references_modified=False,task_success='NOT_VALIDATED',substep_clearance='NOT_AUDITED',scope='Native cross-hand/hand-body and left-thumb nonadjacent hand links; other samehand pairs not audited')
assert hashlib.sha256(source_file.read_bytes()).hexdigest()==source_sha
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
