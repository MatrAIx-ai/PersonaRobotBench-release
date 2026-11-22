"""Align a standard basket to the immutable source root frame, never lower it.

Yaw/XY follow the shared task-model convention. Vertical placement follows the
same source-foot floor initialization as the physical worker: the rim remains
3.05m above that floor. Robot, ball, arrays and all numeric thresholds freeze.
"""
from pathlib import Path
import argparse,json,hashlib,shutil,sys
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdPhysics
from fit_sports_initial_contact import source_for
from fit_racket_scene_objects import matrix_pose,fingerprint
from audit_initial_prop_overlaps import solid_points
from sports_scene_setup import initialize_source_scene
p=argparse.ArgumentParser();p.add_argument('--number',type=int,choices=[605,606],required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=Path(__import__('fit_sports_initial_contact').__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();src,motion,digest=source_for(a.number);oldscene=a.base/'scene'/str(a.number);initial=oldscene/'initial.usdc';configfile=oldscene/'private_scoring_config.json';oldconfig=json.loads(configfile.read_text())
entry=next(x for x in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==a.number);asset=root/entry['scene']/'initial.usda';specfile=asset.parent/'scene.json';spec=json.loads(specfile.read_text());canonical_cfgfile=asset.parent/'object_success.json';canonical_cfg=json.loads(canonical_cfgfile.read_text());assert canonical_cfg['hoop_center_m'][2]==3.05
files=[motion,initial,configfile,oldscene/'fit.json',a.base/'finger_adapter.json',a.base/'report.json',asset,specfile,canonical_cfgfile,Path(__file__)];dependencies={str(f):sha(f) for f in files}
for name in ('fit_sports_initial_contact','fit_racket_scene_objects','audit_initial_prop_overlaps','sports_scene_setup','interaction_geometry'):
 f=Path(sys.modules[name].__file__).resolve();dependencies[str(f)]=sha(f)
stage=Usd.Stage.Open(Usd.Stage.Open(str(initial)).Flatten());robot_before=fingerprint(stage);cache=UsdGeom.XformCache();goalroot=stage.GetPrimAtPath('/World/Supports/basketball_goal');assert goalroot and not goalroot.GetCustomDataByKey('robobench:standard_court_aligned')
def rim_center(st):
 cc=UsdGeom.XformCache();points=[]
 for v in Usd.PrimRange(st.GetPrimAtPath('/World/Supports/basketball_goal')):
  if v.HasAPI(UsdPhysics.CollisionAPI) and any(n.startswith('Rim') for n in str(v.GetPath()).split('/')):points.append(solid_points(v,cc).mean(0))
 assert points;return np.asarray(points).mean(0)
oldcenter=rim_center(stage);assert np.max(abs(oldcenter-np.asarray(oldconfig['hoop_center_m'])))<1e-5;assert np.max(abs(oldcenter-np.asarray(canonical_cfg['hoop_center_m'])))<1e-5
floor=stage.GetPrimAtPath('/World/Floor');floor_top=float(solid_points(floor,cache)[:,2].max());canonical=Usd.Stage.Open(Usd.Stage.Open(str(asset)).Flatten());canonical_flat_sha=hashlib.sha256(canonical.GetRootLayer().ExportToString().encode()).hexdigest();canonical_floor_top=float(solid_points(canonical.GetPrimAtPath('/World/Floor'),UsdGeom.XformCache())[:,2].max());assert abs(oldcenter[2]-floor_top-3.05)<1e-5
# Temporary canonical clone exactly reproduces runtime floor fitting. Its robot
# changes are never copied back into the fitted scene or source archives.
source_floor=initialize_source_scene(canonical,src,spec)['floor_top_m']
i=list(src['g1_link_names']).index('pelvis');position=src['g1_positions_m'][0,i];q=src['g1_quaternions_wxyz'][0,i];rot=Rotation.from_quat(q[[1,2,3,0]]).as_matrix();yaw=float(np.arctan2(rot[1,0],rot[0,0]));rz=Rotation.from_euler('z',yaw).as_matrix();transform=np.eye(4);transform[:3,:3]=rz;transform[:2,3]=position[:2]-rz[:2,:2]@np.asarray(spec['canonical_root_position_m'])[:2];transform[2,3]=source_floor-canonical_floor_top
current=np.asarray(cache.GetLocalToWorldTransform(goalroot)).T;parent=np.asarray(cache.GetLocalToWorldTransform(goalroot.GetParent())).T;matrix_pose(goalroot,np.linalg.inv(parent)@transform@current);goalroot.SetCustomDataByKey('robobench:standard_court_aligned',True)
floorworld=np.asarray(cache.GetLocalToWorldTransform(floor)).T;floorparent=np.asarray(cache.GetLocalToWorldTransform(floor.GetParent())).T;floorworld[2,3]+=source_floor-floor_top;matrix_pose(floor,np.linalg.inv(floorparent)@floorworld)
newcenter=rim_center(stage);expected=(transform@np.r_[oldcenter,1.])[:3];assert np.max(abs(newcenter-expected))<1e-5;assert abs(newcenter[2]-source_floor-3.05)<1e-5;assert fingerprint(stage)==robot_before
for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Objects')):
 if prim.HasAPI(UsdPhysics.CollisionAPI):assert UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
newconfig={**oldconfig,'hoop_center_m':newcenter.tolist()};assert all(newconfig[k]==v for k,v in oldconfig.items() if k!='hoop_center_m')
a.output.mkdir(parents=True,exist_ok=False);scene=a.output/'scene'/str(a.number);scene.mkdir(parents=True);stage.GetRootLayer().Export(str(scene/'initial.usdc'));(scene/'private_scoring_config.json').write_text(json.dumps(newconfig,indent=2));shutil.copyfile(a.base/'finger_adapter.json',a.output/'finger_adapter.json')
fit=json.loads((oldscene/'fit.json').read_text());fit['standard_court_alignment']=dict(source_root_yaw_xy_mapping=True,source_floor_fitting=True,canonical_hoop_height_above_floor_m=3.05,original_source_archives_modified=False,basket_mesh_dimensions_changed=False,ball_changed=False);(scene/'fit.json').write_text(json.dumps(fit,indent=2));(a.output/'preparer_snapshot.py').write_bytes(Path(__file__).read_bytes());assert all(sha(Path(f))==h for f,h in dependencies.items())
report=dict(number=a.number,status='STANDARD_COURT_FRAME_REPAIRED_NOT_TASK_SUCCESS',dependencies=dependencies,source_motion_sha256=digest,canonical_model_flattened_sha256=canonical_flat_sha,source_arrays_or_timestamps_modified=False,all_robot_properties_unchanged=True,ball_properties_unchanged=True,finger_array_file_unchanged=True,basket_model_dimensions_unchanged=True,numeric_success_thresholds_unchanged=True,only_score_coordinate_fact_updated='hoop_center_m follows the actual aligned rim',height_above_source_floor_m=float(newcenter[2]-source_floor),new_goal_forward_distance_m=float((newcenter[:2]-position[:2])@rz[:2,0]),canonical_horizontal_distance_m=float(np.linalg.norm(oldcenter[:2]-np.asarray(spec['canonical_root_position_m'])[:2])),finger_adapter_sha256=sha(a.output/'finger_adapter.json'),scene_sha256=sha(scene/'initial.usdc'),physical_success='NOT_VALIDATED')
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='dependencies'}),flush=True)
