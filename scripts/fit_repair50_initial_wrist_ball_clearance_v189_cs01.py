"""Bounded initial wrist-only geometry hypotheses, never a source trajectory.

Preserves body23, all finger angles and ball palm-local grasp. Objects are moved
only at t0. Tests wrist/hand-versus-other-body and ball clearance; intrinsic
right-hand geometry, the full clock and physics require independent validation.
"""
from pathlib import Path
import argparse,hashlib,json,itertools,sys
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdPhysics
from interaction_geometry import joint_graph,forward_kinematics,author_pose
from fit_sports_initial_contact import source_for
from inferred_wrist_adapter import load_adapter
from inferred_finger_adapter import load_adapter as load_fingers
from audit_initial_prop_overlaps import solid_points
from convex_signed_distance_coal import convex,distance
from sphere_convex_contact import query,analytic_controls
from fit_racket_scene_objects import matrix_pose
p=argparse.ArgumentParser();p.add_argument('--number',type=int,choices=[606,607],required=True);p.add_argument('--initial',type=Path,required=True);p.add_argument('--wrists',type=Path,required=True);p.add_argument('--source-prior',type=Path,required=True);p.add_argument('--fingers',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();root=Path(__file__).resolve().parents[1];sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
source,motion,digest=source_for(a.number);wrists,_=load_adapter(a.wrists,source,digest,a.number);prior,_=load_adapter(a.source_prior,source,digest,a.number);fingers,_=load_fingers(a.fingers,source,digest,a.number)
deps={str(f):sha(f) for f in (motion,a.initial,a.wrists,a.source_prior,a.fingers,Path(__file__))}
for name in ('interaction_geometry','fit_sports_initial_contact','inferred_wrist_adapter','inferred_finger_adapter','audit_initial_prop_overlaps','convex_signed_distance_coal','sphere_convex_contact','fit_racket_scene_objects'):
    helper=Path(sys.modules[name].__file__).resolve();deps[str(helper)]=sha(helper)
stage=Usd.Stage.Open(str(a.initial));cache=UsdGeom.XformCache();_,graph=joint_graph(stage)
# The complete original native body and explicit hand references define t0.
refs={**dict(zip(source['joint_names'],source['joint_positions_rad'][0])),**wrists[0],**fingers[0]}
chain=[j for j in graph if j[2].startswith('right_wrist_') or j[1].startswith('/World/Robot/right_hand/')]
names=[n for n in wrists[0] if n.startswith('right_')];assert len(names)==3
joints={v.GetName():UsdPhysics.RevoluteJoint(v) for v in stage.Traverse() if v.IsA(UsdPhysics.RevoluteJoint)}
low,high=np.deg2rad([[joints[n].GetLowerLimitAttr().Get(),joints[n].GetUpperLimitAttr().Get()] for n in names]).T
fixed={str(v.GetPath()):np.asarray(cache.GetLocalToWorldTransform(v)).T for v in stage.Traverse() if v.HasAPI(UsdPhysics.RigidBodyAPI)}
elbow='/World/Robot/right_elbow_link';palm='/World/Robot/right_hand/right_hand_palm_link'
def poses(q):
    out=dict(fixed);out.update(forward_kinematics(fixed[elbow],chain,{**refs,**dict(zip(names,q))},elbow));return out
warm=np.array([refs[n] for n in names]);goal=np.array([prior[0][n] for n in names])
assert max(np.max(abs(m-fixed[k])) for k,m in poses(warm).items())<1e-7
moving={j[1] for j in chain};shapes=[]
for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
    if not v.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(v).GetCollisionEnabledAttr().Get() is False:continue
    owner=v
    while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
    key=str(owner.GetPath());m=fixed[key];vertices=(solid_points(v,cache)-m[:3,3])@m[:3,:3]
    shapes.append(dict(path=str(v.GetPath()),owner=key,vertices=vertices,shape=convex(vertices),moving=key in moving))
adjacent={frozenset((j[0],j[1])) for j in graph}
pairs=[(i,j) for i,x in enumerate(shapes) for j,y in enumerate(shapes) if i<j and x['moving']!=y['moving'] and frozenset((x['owner'],y['owner'])) not in adjacent]
ball=stage.GetPrimAtPath('/World/Objects/basketball');sphere=next(v for v in Usd.PrimRange(ball) if v.IsA(UsdGeom.Sphere));radius=UsdGeom.Sphere(sphere).GetRadiusAttr().Get();assert abs(radius-.06)<1e-8
center0=np.asarray(cache.GetLocalToWorldTransform(sphere)).T[:3,3];center_local=(np.linalg.inv(fixed[palm])@np.r_[center0,1.])[:3]
target=poses(goal)[palm][:3,:3]
def evaluate(q):
    world=poses(q);center=world[palm][:3,:3]@center_local+world[palm][:3,3]
    points=[x['vertices']@world[x['owner']][:3,:3].T+world[x['owner']][:3,3] for x in shapes]
    lows=np.array([v.min(0) for v in points]);highs=np.array([v.max(0) for v in points]);robot=[]
    for i,j in pairs:
        if (np.maximum(lows[j]-highs[i],lows[i]-highs[j])>.002).any():robot.append(.002);continue
        x,y=shapes[i],shapes[j];robot.append(distance(x['shape'],world[x['owner']],y['shape'],world[y['owner']]))
    ballg=[query(x['shape'],world[x['owner']],radius,center)[0] for x in shapes]
    return world,center,np.asarray(robot),np.asarray(ballg)
def residual(q):
    world,center,robot,ballg=evaluate(q)
    orientation=Rotation.from_matrix(target.T@world[palm][:3,:3]).as_rotvec()
    return np.r_[np.minimum(robot,0)*2000,np.minimum(ballg-.00015,0)*2000,.01*orientation]
a.output.mkdir(parents=True,exist_ok=False);(a.output/'fitter_snapshot.py').write_bytes(Path(__file__).read_bytes());(a.output/'analytic_controls.json').write_text(json.dumps(analytic_controls(),indent=2))
seeds=[warm,goal,np.clip(np.zeros(3),low,high)]+[low+(high-low)*np.array(x) for x in itertools.product((.1,.5,.9),repeat=3)]
ranked=sorted(seeds,key=lambda q:float(np.linalg.norm(residual(q))))[:4];rows=[]
for i,seed in enumerate(ranked):
    fit=least_squares(residual,np.clip(seed,low+1e-8,high-1e-8),bounds=(low,high),max_nfev=100,ftol=1e-9,xtol=1e-9,gtol=1e-8,diff_step=1e-4)
    world,center,robot,ballg=evaluate(fit.x);clear=bool(robot.min()>=-1e-7 and ballg.min()>=-1e-7)
    item=dict(seed=i,status='INITIAL_LIMITED_CLEARANCE_CANDIDATE' if clear else 'REJECTED_INITIAL_WRIST_GEOMETRY',right_wrist_positions_rad=dict(zip(names,fit.x.tolist())),minimum_selected_robot_gap_m=float(robot.min()),minimum_ball_robot_gap_m=float(ballg.min()),source_orientation_prior_error_deg=float(np.rad2deg(Rotation.from_matrix(target.T@world[palm][:3,:3]).magnitude())),physical_success='NOT_VALIDATED',optimizer_evaluations=int(fit.nfev))
    rows.append(item);(a.output/'progress.json').write_text(json.dumps(dict(samples=rows,task_accepted=False),indent=2));print(json.dumps(item),flush=True)
    if clear:
        preview=Usd.Stage.Open(stage.Flatten());author_pose(preview,{k:world[k] for k in moving});m=np.asarray(cache.GetLocalToWorldTransform(ball)).T.copy();m[:3,3]+=center-center0;matrix_pose(preview.GetPrimAtPath(ball.GetPath()),m);preview.GetRootLayer().Export(str(a.output/'private_initial_candidate.usdc'));break
assert all(sha(Path(f))==h for f,h in deps.items())
report=dict(number=a.number,status='COMPLETED_INITIAL_WRIST_GEOMETRY_HYPOTHESES',dependencies=deps,source_motion_sha256=digest,source_body23_and_clock_modified=False,all_fingers_frozen=True,changed_inferred_initial_channels=names,
    scope='Initial right-wrist/hand versus other-body and ball clearance only; no intrinsic right-hand, full-clock, physical task or source-persona acceptance',samples=rows,physical_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(report,indent=2))
