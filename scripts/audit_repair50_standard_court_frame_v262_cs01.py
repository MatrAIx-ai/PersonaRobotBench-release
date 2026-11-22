"""Read-only frame audit of standard-height basketball targets versus source root.

No scene, source, motion, criterion or controller is modified.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdPhysics
from fit_sports_initial_contact import source_for
p=argparse.ArgumentParser();p.add_argument('--number',type=int,choices=[605,606],required=True);p.add_argument('--preparation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=Path(__import__('fit_sports_initial_contact').__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();src,motion,digest=source_for(a.number)
scene=a.preparation/'scene'/str(a.number);configfile=scene/'private_scoring_config.json';initial=scene/'initial.usdc';config=json.loads(configfile.read_text());entry=next(x for x in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==a.number);specfile=root/entry['scene']/'scene.json';spec=json.loads(specfile.read_text());canonical=root/entry['scene']/'object_success.json';canonical_config=json.loads(canonical.read_text());assert canonical_config['hoop_center_m'][2]==3.05
stage=Usd.Stage.Open(str(initial));cache=UsdGeom.XformCache();i=list(src['g1_link_names']).index('pelvis');pos=src['g1_positions_m'][0,i];q=src['g1_quaternions_wxyz'][0,i];rot=Rotation.from_quat(q[[1,2,3,0]]).as_matrix();yaw=float(np.arctan2(rot[1,0],rot[0,0]));front=np.array([np.cos(yaw),np.sin(yaw)]);goal=np.asarray(config['hoop_center_m']);delta=goal[:2]-pos[:2]
from audit_initial_prop_overlaps import solid_points
rim_centers=[]
for v in Usd.PrimRange(stage.GetPrimAtPath('/World/Supports/basketball_goal')):
 if v.HasAPI(UsdPhysics.CollisionAPI) and any(part.startswith('Rim') for part in str(v.GetPath()).split('/')):
  pts=solid_points(v,cache);rim_centers.append(pts.mean(axis=0))
assert rim_centers,'No modeled collision rim found'
modeled_center=np.asarray(rim_centers).mean(axis=0)
floor=stage.GetPrimAtPath('/World/Floor');floor_top=float(solid_points(floor,cache)[:,2].max());canonical_goal=np.asarray(canonical_config['hoop_center_m']);expected_xy=pos[:2]+Rotation.from_euler('z',yaw).as_matrix()[:2,:2]@(canonical_goal[:2]-np.asarray(spec['canonical_root_position_m'])[:2]);dependencies={str(f):sha(f) for f in (motion,configfile,initial,specfile,canonical,Path(__file__))}
assert sha(motion)==digest;a.output.mkdir(parents=True,exist_ok=False);report=dict(number=a.number,status='READ_ONLY_COURT_FRAME_DIAGNOSTIC',dependencies=dependencies,source_motion_sha256=digest,source_or_scene_modified=False,goal_height_parameter_m=float(goal[2]),current_scene_floor_top_m=floor_top,current_goal_height_above_scene_floor_m=float(goal[2]-floor_top),source_initial_root_yaw_degrees=float(np.rad2deg(yaw)),current_goal_distance_in_source_forward_direction_m=float(delta@front),current_goal_in_front_of_source_root=bool(delta@front>0),modeled_rim_center_m=modeled_center.tolist(),configured_center_matches_modeled_rim=bool(np.max(abs(goal-modeled_center))<1e-5),rim_collision_primitives=len(rim_centers),horizontal_frame_alignment_error_m=float(np.linalg.norm(goal[:2]-expected_xy)),expected_robot_relative_horizontal_goal_distance_m=float(np.linalg.norm(canonical_goal[:2]-np.asarray(spec['canonical_root_position_m'])[:2])),task_success='NOT_VALIDATED',interpretation='Root yaw and XY placement must match the shared task_model_alignment convention; height must remain3.05m above the floor. This audit performs no repair.')
(a.output/'auditor_snapshot.py').write_bytes(Path(__file__).read_bytes());(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='dependencies'}),flush=True)
