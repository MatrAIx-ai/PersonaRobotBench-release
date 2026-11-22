"""Object-only initial sphere fit to immutable source and explicit fixed adapters."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdPhysics
from interaction_geometry import joint_graph,forward_kinematics
from inferred_wrist_adapter import load_adapter
from inferred_finger_adapter import load_adapter as load_fingers
from fit_sports_initial_contact import source_for
from fit_racket_scene_objects import matrix_pose,fingerprint
from fit_repair50_bimanual_ball_cs01 import ConvexSurface
from audit_initial_prop_overlaps import solid_points
p=argparse.ArgumentParser();p.add_argument('--number',type=int,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--wrists',type=Path,required=True);p.add_argument('--fingers',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=False);(a.output/'fitter_snapshot.py').write_bytes(Path(__file__).read_bytes())
root=Path(__file__).resolve().parents[1];source,motion,sha=source_for(a.number);wrists,_=load_adapter(a.wrists,source,sha,a.number);fingers,_=load_fingers(a.fingers,source,sha,a.number)
row=next(x for x in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==a.number);asset=Usd.Stage.Open(str(root/row['scene']/'initial.usda'));spec=json.loads((root/row['scene']/'scene.json').read_text());_,graph=joint_graph(asset)
stage=Usd.Stage.Open(Usd.Stage.Open(str(a.input)).Flatten());cache=UsdGeom.XformCache()
for side in ['left','right']:
 elbow='/World/Robot/'+side+'_elbow_link';anchor=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(elbow))).T;chain=[j for j in graph if j[2].startswith(side+'_wrist_') or j[1].startswith('/World/Robot/'+side+'_hand/')]
 poses=forward_kinematics(anchor,chain,{**spec['initial_joint_positions_rad'],**wrists[0],**fingers[0]},elbow)
 for path,pose in poses.items():
  if path==elbow:continue
  matrix_pose(stage.GetPrimAtPath(path),pose);UsdGeom.Xformable(stage.GetPrimAtPath(path)).SetResetXformStack(True)
cache=UsdGeom.XformCache()
maximum_source_body_error=0.
for i,name in enumerate(source['g1_link_names']):
 if '_wrist_' in str(name):continue
 actual=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Robot/'+str(name)))).T;expected=np.eye(4);expected[:3,3]=source['g1_positions_m'][0,i];expected[:3,:3]=Rotation.from_quat(source['g1_quaternions_wxyz'][0,i][[1,2,3,0]]).as_matrix();maximum_source_body_error=max(maximum_source_body_error,float(abs(actual-expected).max()))
assert maximum_source_body_error<1e-6,'Initial scene source body differs outside explicitly allowed wrists'
before=fingerprint(stage);ball=stage.GetPrimAtPath('/World/Objects/basketball');sphere=next(x for x in Usd.PrimRange(ball) if x.IsA(UsdGeom.Sphere));radius=float(UsdGeom.Sphere(sphere).GetRadiusAttr().Get());bm=np.asarray(cache.GetLocalToWorldTransform(ball)).T;center=bm[:3,3].copy();shapes=[]
for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
 if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:continue
 points=solid_points(prim,cache);path=str(prim.GetPath());side=next((s for s in ['left','right'] if '/'+s+'_hand/' in path),None);terminal=side and any('/'+side+'_hand_'+n+'_link/' in path for n in ['thumb_2','index_1','middle_1']);shapes.append(dict(path=path,side=side,terminal=bool(terminal),surface=ConvexSurface(points),center=points.mean(0)))
tips=[i for i,s in enumerate(shapes) if s['terminal']];assert len(tips)==6
search_center=np.mean([shapes[i]['center'] for i in tips],axis=0);lo=search_center-.25;hi=search_center+.25

def gaps(c):return np.array([s['surface'].query_signed(c)[0]-radius for s in shapes])
def residual(c):
 g=gaps(c);return np.r_[2000*np.minimum(g-.00015,0),100*(g[tips]-.0003),.02*(c-center)]
seeds=[center,np.mean([shapes[i]['center'] for i in tips],axis=0),center+[0,.05,0],center+[0,-.05,0]];fits=[least_squares(residual,np.clip(c,lo+1e-8,hi-1e-8),bounds=(lo,hi),max_nfev=120) for c in seeds];fit=min(fits,key=lambda f:np.linalg.norm(f.fun));g=gaps(fit.x);new=bm.copy();new[:3,3]=fit.x;matrix_pose(ball,new);UsdGeom.Xformable(ball).SetResetXformStack(True);assert fingerprint(stage)==before;assert hashlib.sha256(motion.read_bytes()).hexdigest()==sha
near={side:int(sum(abs(g[i])<=.001 for i in tips if shapes[i]['side']==side)) for side in ['left','right']};clear=bool(g.min()>=-1e-7)
report=dict(number=a.number,status='OBJECT_ONLY_BIMANUAL_CONTACT_CANDIDATE' if clear and min(near.values())>=2 else 'REJECTED_CLEARANCE_OR_MISSING_BIMANUAL_CONTACT',minimum_ball_robot_gap_m=float(g.min()),near_terminal_contacts_by_hand=near,robot_unchanged_by_object_fit=True,initial_nonwrist_body_max_error=maximum_source_body_error,source_arrays_or_timestamps_modified=False,source_motion_sha256=sha,wrist_adapter_sha256=hashlib.sha256(a.wrists.read_bytes()).hexdigest(),finger_adapter_sha256=hashlib.sha256(a.fingers.read_bytes()).hexdigest(),sphere_radius_m=radius,object_translation_m=(fit.x-center).tolist(),contacts=[dict(path=s['path'],gap_m=float(v)) for s,v in zip(shapes,g)],physical_task_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(report,indent=2));stage.GetRootLayer().Export(str(a.output/'initial.usdc'));(a.output/'fitter_snapshot.py').write_bytes(Path(__file__).read_bytes());(a.output/'fit.json').write_text(json.dumps(dict(objects=[dict(path=str(ball.GetPath()),position_m=fit.x.tolist())],object_only_fit=report['status']),indent=2));print(json.dumps({k:v for k,v in report.items() if k!='contacts'}),flush=True)
