"""Move only the prop to preserve its palm-relative initial placement.

The new wrist is a separately audited morphology adapter, not baked into robot
prims here. Runtime scene composition applies that adapter explicitly.
"""
from pathlib import Path
import argparse, hashlib, json, shutil
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation
from interaction_geometry import joint_graph, forward_kinematics
from audit_initial_prop_overlaps import solid_points
from fit_racket_scene_objects import fingerprint, matrix_pose
from fit_sports_initial_contact import source_for
from fit_sports_in_hand import distance, surface
from inferred_wrist_adapter import load_adapter

p=argparse.ArgumentParser();p.add_argument('--number',type=int,required=True);p.add_argument('--scene',type=Path,required=True)
p.add_argument('--fit',type=Path,required=True);p.add_argument('--wrist-adapter',type=Path,required=True)
p.add_argument('--finger-adapter',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[1];source,motion,sha=source_for(a.number)
wrists,record=load_adapter(a.wrist_adapter,source,sha,a.number)
fingers=json.loads(a.finger_adapter.read_text());assert fingers['source_motion_sha256']==sha
row=next(x for x in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if x['number']==a.number)
asset=Usd.Stage.Open(str(root/row['scene']/'initial.usda'));_,graph=joint_graph(asset)
stage=Usd.Stage.Open(Usd.Stage.Open(str(a.scene)).Flatten());before=fingerprint(stage);cache=UsdGeom.XformCache()
side='right';elbow='/World/Robot/right_elbow_link';palm='/World/Robot/right_hand/right_hand_palm_link'
chain=[j for j in graph if j[2].startswith('right_wrist_') or j[1].startswith('/World/Robot/right_hand/')]
old_palm=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(palm))).T
anchor=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(elbow))).T
new_poses=forward_kinematics(anchor,chain,{**fingers['finger_positions_rad'],**wrists[0]},elbow)
delta=new_poses[palm]@np.linalg.inv(old_palm);ball=stage.GetPrimAtPath('/World/Objects/basketball')
old_ball=np.asarray(cache.GetLocalToWorldTransform(ball)).T;new_ball=delta@old_ball;matrix_pose(ball,new_ball)
UsdGeom.Xformable(ball).SetResetXformStack(True)
sphere=next(v for v in Usd.PrimRange(ball) if v.IsA(UsdGeom.Sphere));radius=float(UsdGeom.Sphere(sphere).GetRadiusAttr().Get())
center=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(sphere)).T[:3,3];gaps=[]
for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot')):
    if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:continue
    owner=prim
    while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
    points=solid_points(prim,cache);path=str(owner.GetPath())
    if path in new_poses:
        old=np.asarray(cache.GetLocalToWorldTransform(owner)).T
        local=(points-old[:3,3])@old[:3,:3];m=new_poses[path];points=local@m[:3,:3].T+m[:3,3]
    gaps.append(dict(path=str(prim.GetPath()),gap_m=distance(center,surface({'points':points}))-radius))
assert before==fingerprint(stage) and hashlib.sha256(motion.read_bytes()).hexdigest()==sha
a.output.mkdir(parents=True,exist_ok=False);metadata=json.loads((a.fit/'fit.json').read_text())
metadata['objects'][0]['position_m']=center.tolist()
if 'normal' in metadata['objects'][0]:metadata['objects'][0]['normal']=(delta[:3,:3]@np.array(metadata['objects'][0]['normal'])).tolist()
metadata['object_only_wrist_rebase']=dict(wrist_adapter_sha256=hashlib.sha256(a.wrist_adapter.read_bytes()).hexdigest(),
    method='Preserve the prior ball center in palm coordinates; only initial object transform changes',
    minimum_ball_robot_gap_m=min(x['gap_m'] for x in gaps),robot_prims_changed=False,source_arrays_changed=False,
    preview_robot_uses_prior_pose=True,physical_success='NOT_VALIDATED')
(a.output/'fit.json').write_text(json.dumps(metadata,indent=2))
shutil.copy2(a.fit/'private_scoring_config.json',a.output/'private_scoring_config.json')
stage.GetRootLayer().Export(str(a.output/'initial.usdc'))
result=dict(number=a.number,status='CLEAR_INITIAL_BALL_GEOMETRY_CANDIDATE' if min(x['gap_m'] for x in gaps)>=-1e-7 else 'REJECTED_BALL_ROBOT_OVERLAP',
    sphere_center_m=center.tolist(),radius_m=radius,robot_ball_gaps=gaps,
    source_motion_and_timestamps_changed=False,physical_task_success='NOT_VALIDATED')
(a.output/'clearance_report.json').write_text(json.dumps(result,indent=2));print(result['status'],min(x['gap_m'] for x in gaps))
