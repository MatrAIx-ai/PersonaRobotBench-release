"""Project an explicit uncertain wrist adapter onto robot self-clearance.

Only derived wrist values change. No prop geometry, task goals, rewards, shoulder
or elbow fitting, source-array writes, or timestamp modifications enter this fit.
Sampled surface distances guide optimization; exact convex intersections audit it.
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

p=argparse.ArgumentParser();p.add_argument('--number',type=int,required=True)
p.add_argument('--prior',type=Path,required=True);p.add_argument('--fingers',type=Path,required=True)
p.add_argument('--side',choices=['left','right'],default='right');p.add_argument('--output',type=Path,required=True)
p.add_argument('--bidirectional-clearance',action='store_true',help='Also sample obstacle vertices against hand convex planes; exact final audit remains mandatory')
p.add_argument('--audit-only',action='store_true',help='Keep the supplied wrist adapter exactly unchanged; audit current per-frame inferred fingers')
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
code_bytes=Path(__file__).read_bytes();(a.output/'fitter_snapshot.py').write_bytes(code_bytes)
(a.output/'prior_wrist_adapter.json').write_bytes(a.prior.read_bytes())
(a.output/'input_finger_adapter.json').write_bytes(a.fingers.read_bytes())
root=Path(__file__).resolve().parents[1];source,source_file,source_sha=source_for(a.number)
prior,record=load_adapter(a.prior,source,source_sha,a.number)
finger_record=json.loads(a.fingers.read_text());assert finger_record['source_motion_sha256']==source_sha
from inferred_finger_adapter import load_adapter as load_finger_adapter
finger_refs,_=load_finger_adapter(a.fingers,source,source_sha,a.number)
times=source['target_times_seconds']
row=next(x for x in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==a.number)
asset=Usd.Stage.Open(str(root/row['scene']/'initial.usda'));cache=UsdGeom.XformCache();_,graph=joint_graph(asset)
spec=json.loads((root/row['scene']/'scene.json').read_text())
joint_names=[n for n in NAMES if n.startswith(a.side)]
joints={v.GetName():UsdPhysics.RevoluteJoint(v) for v in asset.Traverse() if v.IsA(UsdPhysics.RevoluteJoint)}
low,high=np.deg2rad([[joints[n].GetLowerLimitAttr().Get(),joints[n].GetUpperLimitAttr().Get()] for n in joint_names]).T
chains={side:[j for j in graph if j[2].startswith(side+'_wrist_') or j[1].startswith('/World/Robot/'+side+'_hand/')] for side in ('left','right')}
excluded={frozenset([j[0],j[1]]) for j in graph}
shapes=[]
for prim in Usd.PrimRange(asset.GetPrimAtPath('/World/Robot')):
    if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:continue
    owner=prim
    while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
    m=np.asarray(cache.GetLocalToWorldTransform(owner)).T;vertices=(solid_points(prim,cache)-m[:3,3])@m[:3,:3]
    vertices=vertices[ConvexHull(vertices).vertices]
    selected=np.unique(np.r_[np.linspace(0,len(vertices)-1,min(64,len(vertices))).astype(int),np.argmin(vertices,axis=0),np.argmax(vertices,axis=0)])
    shapes.append(dict(path=str(prim.GetPath()),owner=str(owner.GetPath()),vertices=vertices,samples=vertices[selected],planes=ConvexHull(vertices).equations))
moving=[x for x in shapes if '/'+a.side+'_hand/' in x['owner'] or x['owner'].startswith('/World/Robot/'+a.side+'_wrist_')]
moving_paths={x['path'] for x in moving};others=[x for x in shapes if x['path'] not in moving_paths]
values={name:list(v) for name,v in record['wrist_positions_rad'].items()};audit=[];previous=None
names=list(source['g1_link_names'])
for k in range(len(times)):
    fingers=finger_refs[k]
    body={}
    for j,name in enumerate(names):
        m=np.eye(4);m[:3,:3]=Rotation.from_quat(source['g1_quaternions_wxyz'][k,j][[1,2,3,0]]).as_matrix();m[:3,3]=source['g1_positions_m'][k,j];body['/World/Robot/'+name]=m
    fallback=forward_kinematics(body['/World/Robot/pelvis'],graph,{**spec['initial_joint_positions_rad'],**dict(zip(source['joint_names'],source['joint_positions_rad'][k])),**fingers})
    for path,pose in fallback.items():body.setdefault(path,pose)
    other_side='left' if a.side=='right' else 'right';other_root='/World/Robot/'+other_side+'_elbow_link'
    body.update(forward_kinematics(body[other_root],chains[other_side],{**spec['initial_joint_positions_rad'],**fingers,**prior[k]},other_root))
    elbow='/World/Robot/'+a.side+'_elbow_link';anchor=body[elbow]
    obstacles=[]
    for shape in others:
        m=body[shape['owner']];points=shape['vertices']@m[:3,:3].T+m[:3,3]
        if np.linalg.norm(np.maximum(np.maximum(points.min(0)-anchor[:3,3],anchor[:3,3]-points.max(0)),0))>.45:continue
        planes=shape['planes'];normal=planes[:,:3]@m[:3,:3].T
        obstacles.append((shape,points,normal,planes[:,3]-normal@m[:3,3]))
    pairs=[(shape,obstacle) for shape in moving for obstacle in obstacles if frozenset([shape['owner'],obstacle[0]['owner']]) not in excluded]
    base=np.array([prior[k][name] for name in joint_names]);dt=float(times[k]-times[k-1]) if k else None
    lo=np.maximum(low,base-.7);hi=np.minimum(high,base+.7)
    if previous is not None:lo=np.maximum(lo,previous-6*dt);hi=np.minimum(hi,previous+6*dt)
    if np.any(lo>=hi):raise RuntimeError(f'No feasible morphology/rate interval at original frame {k}; source untouched')
    def poses(q):return forward_kinematics(anchor,chains[a.side],{**spec['initial_joint_positions_rad'],**fingers,**dict(zip(joint_names,q))},elbow)
    def residual(q):
        transforms=poses(q);penetrations=[];points_by_shape={};bounds_by_shape={}
        for shape in moving:
            m=transforms[shape['owner']];points_by_shape[shape['path']]=shape['samples']@m[:3,:3].T+m[:3,3]
            complete=shape['vertices']@m[:3,:3].T+m[:3,3];bounds_by_shape[shape['path']]=(complete.min(0),complete.max(0))
        for shape,(_,obstacle_points,normal,offset) in pairs:
            points=points_by_shape[shape['path']]
            # A 2 mm separating AABB gap proves the 1 mm clearance objective.
            # This prunes distant body parts, not candidate contacts. The final
            # audit still uses full convex hulls without this sampling shortcut.
            shape_lo,shape_hi=bounds_by_shape[shape['path']]
            if (np.maximum(obstacle_points.min(0)-shape_hi,shape_lo-obstacle_points.max(0))>.002).any():
                penetrations.append(np.zeros(len(points)))
                if a.bidirectional_clearance:penetrations.append(np.zeros(len(obstacle_points)))
                continue
            signed=(points@normal.T+offset).max(axis=1)
            penetrations.append(np.minimum(signed-.001,0)*2000)
            if a.bidirectional_clearance:
                # Vertex inclusion is asymmetric: a thin wrist collider may
                # contain a hip vertex without any sampled wrist vertex inside
                # the hip. Test both directions, retaining exact convex audit.
                m=transforms[shape['owner']];planes=shape['planes']
                moving_normals=planes[:,:3]@m[:3,:3].T
                moving_offset=planes[:,3]-moving_normals@m[:3,3]
                reverse=(obstacle_points@moving_normals.T+moving_offset).max(axis=1)
                penetrations.append(np.minimum(reverse-.001,0)*2000)
        return np.concatenate(penetrations+[.2*(q-base),.05*(q-(base if previous is None else previous))])
    starts=[base if previous is None else previous]
    if k==0:starts += [base+np.array([-.4,0,0]),base+np.array([0,.4,0]),base+np.array([0,0,.4])]
    if a.audit_only:
        previous=base.copy();fit_norm=None
    else:
        fits=[least_squares(residual,np.clip(start,lo+1e-8,hi-1e-8),bounds=(lo,hi),max_nfev=70) for start in starts]
        fit=min(fits,key=lambda f:np.linalg.norm(f.fun));previous=fit.x.copy();fit_norm=float(np.linalg.norm(fit.fun))
    transforms=poses(previous);hits=[]
    for shape,(obstacle,points,_,_) in pairs:
        m=transforms[shape['owner']];candidate=shape['vertices']@m[:3,:3].T+m[:3,3]
        if (np.minimum(candidate.max(0),points.max(0))-np.maximum(candidate.min(0),points.min(0))<=0).any():continue
        radius=depth(hull(candidate),hull(points))
        if radius>.0003:hits.append(dict(hand=shape['path'],other=obstacle['path'],interior_radius_m=radius))
    for i,name in enumerate(joint_names):values[name][k]=float(previous[i])
    audit.append(dict(frame=k,exact_convex_overlaps=hits,delta_from_prior_rad=(previous-base).tolist(),residual=fit_norm))
    (a.output/'progress.json').write_text(json.dumps(dict(status='RUNNING_NOT_ACCEPTED',completed_frames=k+1,total_frames=len(times),last_frame=audit[-1]),indent=2))
    if k%10==0:print('CLEARANCE_FRAME',k,len(times),'overlaps',len(hits),flush=True)
record.update(wrist_positions_rad=values,orientation_mode='SOURCE_WORLD_HAND_FRAME_WITH_EXPLICIT_MORPHOLOGY_SELF_CLEARANCE_PROJECTION',
    derived_from_wrist_adapter_sha256=hashlib.sha256(a.prior.read_bytes()).hexdigest(),
    clearance_finger_adapter_sha256=hashlib.sha256(a.fingers.read_bytes()).hexdigest(),
    morphology_projection=dict(goal='Robot self-clearance only; no object or outcome inputs',side=a.side,max_delta_per_axis_rad=.7,
        audit_only=a.audit_only,rate_limit_rad_s=6.,bidirectional_vertex_clearance=a.bidirectional_clearance,sampled_surface_target_clearance_m=.001,exact_convex_interior_tolerance_m=.0003,frames=audit),
    source_archive_modified=False,task_goals_used=False,shoulder_elbow_optimization=False,
    code_sha256=hashlib.sha256(code_bytes).hexdigest())
assert hashlib.sha256(source_file.read_bytes()).hexdigest()==source_sha
(a.output/'wrist_adapter.json').write_text(json.dumps(record,indent=2))
report=dict(number=a.number,status='CLEAR_NATIVE_FRAME_HAND_BODY_GEOMETRY_CANDIDATE' if not any(x['exact_convex_overlaps'] for x in audit) else 'UNRESOLVED_NATIVE_FRAME_HAND_BODY_COLLISIONS',
    frames=len(times),frames_with_overlap=sum(bool(x['exact_convex_overlaps']) for x in audit),source_arrays_modified=False,
    untouched_nonwrist_joints=23,task_success='NOT_VALIDATED',substep_clearance='NOT_YET_AUDITED')
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
