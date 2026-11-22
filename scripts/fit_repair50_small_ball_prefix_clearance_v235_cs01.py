"""Scene-only bounded G1 small-ball fit; never change robot references.

Authored size hypothesis with standard-ball controls retained. No source
measurement or physics success claim. All robot colliders remain enabled.
"""
from pathlib import Path
import argparse,hashlib,json,sys,shutil
import numpy as np
from scipy.optimize import least_squares
from pxr import Usd,UsdGeom,UsdPhysics,Gf
from audit_initial_prop_overlaps import solid_points
from convex_signed_distance_coal import convex
from sphere_convex_contact import query,analytic_controls
from fit_sports_initial_contact import source_for
from fit_racket_scene_objects import matrix_pose
from interaction_geometry import joint_graph,forward_kinematics
from inferred_wrist_adapter import load_adapter as load_wrists
from source_pose_sampling import between_positions,between_quaternions
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('--number',type=int,choices=[605,606,607],required=True);p.add_argument('--initial',type=Path,required=True);p.add_argument('--fingers',type=Path,required=True);p.add_argument('--wrists',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=Path(__import__('fit_sports_initial_contact').__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
src,motion,digest=source_for(a.number);dependencies={str(f):sha(f) for f in (motion,a.initial,a.fingers,a.wrists,Path(__file__))}
for name in ('interaction_geometry','inferred_wrist_adapter','source_pose_sampling','audit_initial_prop_overlaps','convex_signed_distance_coal','sphere_convex_contact','fit_racket_scene_objects','fit_sports_initial_contact'):
 f=Path(sys.modules[name].__file__).resolve();dependencies[str(f)]=sha(f)
stage=Usd.Stage.Open(Usd.Stage.Open(str(a.initial)).Flatten());cache=UsdGeom.XformCache();shapes=[]
for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
 if not v.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(v).GetCollisionEnabledAttr().Get() is False:continue
 owner=v
 while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
 pose=np.asarray(cache.GetLocalToWorldTransform(owner)).T;vertices=(solid_points(v,cache)-pose[:3,3])@pose[:3,:3]
 shapes.append(dict(path=str(v.GetPath()),owner=str(owner.GetPath()),pose=pose,shape=convex(vertices)))
thumb=[i for i,x in enumerate(shapes) if '/right_hand/' in x['owner'] and 'thumb_' in x['owner']];fingers=[i for i,x in enumerate(shapes) if '/right_hand/' in x['owner'] and any(n in x['owner'] for n in ('middle_','index_'))];assert thumb and fingers
ball=stage.GetPrimAtPath('/World/Objects/basketball');sphere=next(v for v in Usd.PrimRange(ball) if v.IsA(UsdGeom.Sphere));radius0=UsdGeom.Sphere(sphere).GetRadiusAttr().Get();assert abs(radius0-.06)<1e-8
center0=np.asarray(cache.GetLocalToWorldTransform(sphere)).T[:3,3];original_ball_matrix=np.asarray(cache.GetLocalToWorldTransform(ball)).T

# Counterfactual attached-ball clearance is a SEARCH hypothesis only. No object
# trajectory is written or commanded; dynamic physical controls remain mandatory.
wrists,_=load_wrists(a.wrists,src,digest,a.number);_,graph=joint_graph(stage)
entry=next(x for x in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==a.number)
specfile=root/entry['scene']/'scene.json';spec=json.loads(specfile.read_text());dependencies[str(specfile)]=sha(specfile)
palm='/World/Robot/right_hand/right_hand_palm_link';palm0=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(palm))).T
critical_times=[t for t in (0.,.1,.2,.3,.4,.45,.475,.5,.55,.6,.65,.7,.75,.8) if t<=src['target_times_seconds'][-1]]
critical=[];clock=src['target_times_seconds'];nonhand=[v for v in shapes if '/left_hand/' not in v['owner'] and '/right_hand/' not in v['owner']]
for t in critical_times:
 k=min(max(int(np.searchsorted(clock,t,side='right')-1),0),len(clock)-2);u=float((t-clock[k])/(clock[k+1]-clock[k]));pp=between_positions(src['g1_positions_m'][k],src['g1_positions_m'][k+1],u);qq=between_quaternions(src['g1_quaternions_wxyz'][k],src['g1_quaternions_wxyz'][k+1],u);body={}
 for j,n in enumerate(src['g1_link_names']):
  m=np.eye(4);m[:3,3]=pp[j];m[:3,:3]=Rotation.from_quat(qq[j][[1,2,3,0]]).as_matrix();body['/World/Robot/'+n]=m
 refs={**spec['initial_joint_positions_rad'],**dict(zip(src['joint_names'],(1-u)*src['joint_positions_rad'][k]+u*src['joint_positions_rad'][k+1])),**{n:(1-u)*wrists[k][n]+u*wrists[k+1][n] for n in wrists[k]}}
 for n,m in forward_kinematics(body['/World/Robot/pelvis'],graph,refs).items():body.setdefault(n,m)
 for side in ('left','right'):
  elbow='/World/Robot/'+side+'_elbow_link';chain=[j for j in graph if j[2].startswith(side+'_wrist_') or j[1].startswith('/World/Robot/'+side+'_hand/')];body.update(forward_kinematics(body[elbow],chain,refs,elbow))
 if t==0:
  assert max(abs(body[x['owner']]-x['pose']).max() for x in nonhand)<2e-6
  assert abs(body[palm]-palm0).max()<2e-6
 critical.append((t,body))
def predicted_nonhand_gaps(x):
 local=(np.linalg.inv(palm0)@np.r_[x[:3],1.])[:3];gaps=[]
 for t,body in critical:
  center=body[palm][:3,:3]@local+body[palm][:3,3]
  gaps.extend(query(v['shape'],body[v['owner']],x[3],center)[0] for v in nonhand)
 return np.asarray(gaps)

def evaluate(x):return np.array([query(s['shape'],s['pose'],x[3],x[:3])[0] for s in shapes])
def residual(x):
 gaps=evaluate(x)
 return np.r_[5000*np.minimum(predicted_nonhand_gaps(x)-.01,0),2000*np.minimum(gaps-.00015,0),200*(gaps[thumb].min()-.0003),200*(gaps[fingers].min()-.0003),.1*(x[3]-.06),.01*(x[:3]-center0)]
a.output.mkdir(parents=True,exist_ok=False);(a.output/'fitter_snapshot.py').write_bytes(Path(__file__).read_bytes());(a.output/'analytic_controls.json').write_text(json.dumps(analytic_controls(),indent=2));rows=[];best=None
low=np.r_[center0-.12,.025];high=np.r_[center0+.12,.06]
for seed,radius in enumerate((.06,.05,.04,.03,.025)):
 start=np.r_[center0,radius];fit=least_squares(residual,np.clip(start,low+1e-9,high-1e-9),bounds=(low,high),max_nfev=150,diff_step=1e-4,ftol=1e-10,xtol=1e-10,gtol=1e-8);gaps=evaluate(fit.x);predicted_min=float(predicted_nonhand_gaps(fit.x).min());clear=bool(gaps.min()>=-1e-7 and predicted_min>=.01-1e-6);near=bool(gaps[thumb].min()<=.001 and gaps[fingers].min()<=.001)
 row=dict(seed=seed,radius_m=float(fit.x[3]),minimum_gap_m=float(gaps.min()),thumb_gap_m=float(gaps[thumb].min()),opposing_finger_gap_m=float(gaps[fingers].min()),robot_arrays_unchanged=True,predicted_attached_nonhand_minimum_gap_m=predicted_min,search_nonhand_margin_m=.01,geometric_candidate=clear and near,nfev=int(fit.nfev),optimizer_success=bool(fit.success),optimizer_message=str(fit.message));rows.append(row);(a.output/'progress.json').write_text(json.dumps(dict(status='SEARCH_NOT_ACCEPTED',samples=rows),indent=2));print(json.dumps(row),flush=True)
 if clear and near:best=fit.x;break
assert all(sha(Path(f))==h for f,h in dependencies.items())
report=dict(number=a.number,status='REJECTED_INITIAL_GEOMETRY_SEARCH' if best is None else 'INITIAL_CONTACT_GEOMETRY_CANDIDATE_NOT_PHYSICAL_SUCCESS',dependencies=dependencies,samples=rows,original_body23_wrists_fingers_and_clock_preserved=True,physical_success='NOT_VALIDATED',canonical_standard_ball_replaced=False,authored_radius_search_m=[.025,.06],authored_center_search_extent_m=.12,counterfactual_attachment_used_only_for_geometry_search=True,object_runtime_constraints_created=0,predicted_check_times_s=critical_times,search_nonhand_margin_m=.01,all_actual_physical_measurements_still_required=True)
if best is not None:
 radius=float(best[3]);center=best[:3];ratio=radius/.06
 for v in Usd.PrimRange(ball):
  if not v.IsA(UsdGeom.Boundable):continue
  assert v.IsA(UsdGeom.Sphere) or v.IsA(UsdGeom.Cylinder)
  m=np.asarray(UsdGeom.Xformable(v).GetLocalTransformation()).T;m[:3,3]*=ratio;matrix_pose(v,m)
  if v.IsA(UsdGeom.Sphere):UsdGeom.Sphere(v).GetRadiusAttr().Set(UsdGeom.Sphere(v).GetRadiusAttr().Get()*ratio)
  else:
   g=UsdGeom.Cylinder(v);g.GetRadiusAttr().Set(g.GetRadiusAttr().Get()*ratio);g.GetHeightAttr().Set(g.GetHeightAttr().Get()*ratio)
  UsdGeom.Boundable(v).GetExtentAttr().Clear()
 bm=original_ball_matrix.copy();bm[:3,3]+=center-center0;matrix_pose(ball,bm);mass=.6*(radius/.105)**3;inertia=.4*mass*radius**2;api=UsdPhysics.MassAPI.Apply(ball);api.CreateMassAttr(mass);api.CreateDiagonalInertiaAttr(Gf.Vec3f(inertia,inertia,inertia));api.CreateCenterOfMassAttr(Gf.Vec3f(0,0,0));api.CreatePrincipalAxesAttr(Gf.Quatf(1,Gf.Vec3f(0,0,0)))
 assert not UsdPhysics.RigidBodyAPI(ball).GetKinematicEnabledAttr().Get()
 assert all(UsdPhysics.CollisionAPI(v).GetCollisionEnabledAttr().Get() is not False for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Objects')) if v.HasAPI(UsdPhysics.CollisionAPI))
 actual_center=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(sphere)).T[:3,3];assert np.max(abs(actual_center-center))<1e-8;assert abs(UsdGeom.Sphere(sphere).GetRadiusAttr().Get()-radius)<1e-8
 scene=a.output/'scene'/str(a.number);scene.mkdir(parents=True);stage.GetRootLayer().Export(str(scene/'initial.usdc'));shutil.copyfile(a.fingers,a.output/'finger_adapter.json')
 entry=next(x for x in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==a.number);configfile=root/entry['scene']/'object_success.json';c=json.loads(configfile.read_text());c['ball_radius_m']=radius;(scene/'private_scoring_config.json').write_text(json.dumps(c,indent=2));dependencies[str(configfile)]=sha(configfile)
 variant=dict(name='g1_adapted_small_ball',radius_m=radius,mass_kg=mass,diagonal_inertia_kg_m2=[inertia]*3,authored_not_source_measured=True,mass_rule='Canonical bulk-density scale and solid-sphere inertia',standard_control_preserved=True,physical_success='NOT_VALIDATED')
 (scene/'fit.json').write_text(json.dumps(dict(number=a.number,objects=[dict(path='/World/Objects/basketball',position_m=center.tolist())],g1_ball_variant=variant,source_motion_or_clock_modified=False,initial_object_only_fitted=True,hand_adapter_required=True),indent=2));report.update(variant=variant,minimum_ball_robot_gap_m=float(evaluate(best).min()),finger_adapter_sha256=sha(a.fingers),wrist_adapter_sha256=sha(a.wrists),scene_sha256=sha(scene/'initial.usdc'))
assert all(sha(Path(f))==h for f,h in dependencies.items())
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ('dependencies','samples')}),flush=True)
