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
moving=[s for s in shapes if s['side']=='left'];fixed=[s for s in shapes if s['side']!='left']
cross=[(x,y) for x in moving for y in moving if x['side']=='left' and y['side']=='right']
times=source['target_times_seconds'];values={n:[] for n in NAMES};audit=[];previous=None
for k,t in enumerate(times):
    body={}
    for j,name in enumerate(source['g1_link_names']):
        m=np.eye(4);m[:3,:3]=Rotation.from_quat(source['g1_quaternions_wxyz'][k,j][[1,2,3,0]]).as_matrix();m[:3,3]=source['g1_positions_m'][k,j];body['/World/Robot/'+name]=m
    all_joints={**spec['initial_joint_positions_rad'],**dict(zip(source['joint_names'],source['joint_positions_rad'][k])),**fingers[k],**prior[k]}
    for name,m in forward_kinematics(body['/World/Robot/pelvis'],graph,all_joints).items():body.setdefault(name,m)
    right_elbow='/World/Robot/right_elbow_link'
    body.update(forward_kinematics(body[right_elbow],chains['right'],all_joints,right_elbow))
    anchors={s:body['/World/Robot/'+s+'_elbow_link'] for s in chains}
    nearby=[]
    for s in fixed:
        m=body[s['owner']];points=s['vertices']@m[:3,:3].T+m[:3,3]
        if min(np.linalg.norm(np.maximum(np.maximum(points.min(0)-anchor[:3,3],anchor[:3,3]-points.max(0)),0)) for anchor in anchors.values())<.45:nearby.append(s)
    pairs=[(x,y) for x in moving for y in nearby if frozenset([x['owner'],y['owner']]) not in adjacent]+cross
    base=np.array([prior[k][n] for n in NAMES]);lo=np.maximum(low,base-.7);hi=np.minimum(high,base+.7)
    if previous is not None:lo=np.maximum(lo,previous-6*(t-times[k-1]));hi=np.minimum(hi,previous+6*(t-times[k-1]))
    assert np.all(lo<hi),'Original-clock inferred-wrist rate interval infeasible; no source edits'
    pose_cache=[None,None]
    def transforms(q):
        if pose_cache[0] is not None and np.array_equal(q,pose_cache[0]):return pose_cache[1]
        out=dict(body);refs={**all_joints,**dict(zip(NAMES,q))}
        for s in chains:
            elbow='/World/Robot/'+s+'_elbow_link';out.update(forward_kinematics(anchors[s],chains[s],refs,elbow))
        pose_cache[:]=[q.copy(),out]
        return out
    def geometry(q):
        out={};poses=transforms(q)
        for s in moving+nearby:
            m=poses[s['owner']];v=s['vertices']@m[:3,:3].T+m[:3,3];normals=s['planes'][:,:3]@m[:3,:3].T
            out[s['path']]=(v,s['samples']@m[:3,:3].T+m[:3,3],normals,s['planes'][:,3]-normals@m[:3,3])
        return out
    geometry_shapes=moving+nearby
    shape_ids={shape['path']:i for i,shape in enumerate(geometry_shapes)}
    pair_ids=np.array([(shape_ids[x['path']],shape_ids[y['path']]) for x,y in pairs],dtype=int)
    def residual(q):
        world=geometry(q);poses=transforms(q)
        lows=np.array([world[s['path']][0].min(0) for s in geometry_shapes])
        highs=np.array([world[s['path']][0].max(0) for s in geometry_shapes])
        aidx,bidx=pair_ids.T
        # Identical 2mm sufficient-separation test, evaluated once per shape
        # and vectorized over pairs instead of recomputing all vertex extrema.
        far=(np.maximum(lows[bidx]-highs[aidx],lows[aidx]-highs[bidx])>.002).any(axis=1)
        result=np.zeros(len(pairs))
        for index in np.flatnonzero(~far):
            x,y=pairs[index]
            gap=distance(x['coal_geometry'],poses[x['owner']],y['coal_geometry'],poses[y['owner']])
            result[index]=2000*min(gap-.001,0.)
        return np.r_[result,.2*(q-base),.05*(q-(base if previous is None else previous))]
    starts=[np.array([warm[k][n] for n in NAMES]),base if previous is None else previous]
    fits=[least_squares(residual,np.clip(start,lo+np.minimum(1e-8,(hi-lo)/4),hi-np.minimum(1e-8,(hi-lo)/4)),bounds=(lo,hi),max_nfev=70,diff_step=1e-4) for start in starts]
    fit=min(fits,key=lambda f:np.linalg.norm(f.fun));previous=fit.x.copy();world=geometry(previous);hits=[]
    for x,y in pairs:
        xv=world[x['path']][0];yv=world[y['path']][0]
        if (np.minimum(xv.max(0),yv.max(0))-np.maximum(xv.min(0),yv.min(0))<=0).any():continue
        radius=depth(hull(xv),hull(yv))
        if radius>.0003:hits.append(dict(hand=x['path'],other=y['path'],interior_radius_m=radius))
    for j,n in enumerate(NAMES):values[n].append(float(previous[j]))
    audit.append(dict(frame=k,exact_convex_overlaps=hits,delta_from_original_prior_rad=(previous-base).tolist()))
    (a.output/'progress.json').write_text(json.dumps(dict(status='RUNNING_NOT_ACCEPTED',completed_frames=k+1,total_frames=len(times),last_frame=audit[-1]),indent=2))
    if k%10==0:print('BIMANUAL_CLEARANCE_FRAME',k,len(times),'hits',len(hits),flush=True)
record.update(wrist_positions_rad={**record['wrist_positions_rad'],**values},derived_from_wrist_adapter_sha256=hashlib.sha256(a.prior.read_bytes()).hexdigest(),
    convex_distance_helper_sha256=hashlib.sha256(helper).hexdigest(),
    morphology_projection=dict(distance_method='Coal full convex GJK/EPA signed separation with equivalent vectorized AABB broad phase; final independent LP audit retained',coal_version=getattr(coal,'__version__','unknown'),goal='Joint bimanual hand/body clearance only; no objects or task outcomes',max_delta_per_axis_rad=.7,rate_limit_rad_s=6.,frames=audit),
    source_archive_modified=False,task_goals_used=False,shoulder_elbow_optimization=False,code_sha256=hashlib.sha256(code).hexdigest())
assert hashlib.sha256(source_file.read_bytes()).hexdigest()==source_sha
(a.output/'wrist_adapter.json').write_text(json.dumps(record,indent=2))
report=dict(number=a.number,frames=len(times),frames_with_overlap=sum(bool(x['exact_convex_overlaps']) for x in audit),
    status='CLEAR_NATIVE_FRAME_BIMANUAL_GEOMETRY_CANDIDATE' if not any(x['exact_convex_overlaps'] for x in audit) else 'UNRESOLVED_NATIVE_FRAME_COLLISIONS',
    source_arrays_or_timestamps_modified=False,untouched_nonwrist_joints=23,task_success='NOT_VALIDATED',substep_clearance='NOT_AUDITED',
    scope='Left wrist only, right wrist held exactly at prior; hand/body and cross-hand; same-hand intrinsic collision filtering not newly validated')
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
