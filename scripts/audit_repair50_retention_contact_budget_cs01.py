"""Evaluate the baseline607 geometry against desired retained-ball loads."""
from pathlib import Path
import json,hashlib
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics
from scipy.spatial.transform import Rotation
from interaction_geometry import joint_graph
from audit_initial_prop_overlaps import solid_points
from fit_repair50_bimanual_ball_cs01 import ConvexSurface
from contact_wrench_torque_budget import minimum_contact_torque_factor

ram=Path('/dev/shm/robobench_repair50_20261019');folder=ram/'grip607_contact_patches240_source_v4/607'
scene=folder/'private_initial_scene.usdc';stage=Usd.Stage.Open(str(scene));cache=UsdGeom.XformCache()
required_path=ram/'sports607_desired_retention_wrench_v1.json';required=json.loads(required_path.read_text())
palm='/World/Robot/right_hand/right_hand_palm_link';pm=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(palm))).T
center=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Objects/basketball'))).T[:3,3]
center_local=(center-pm[:3,3])@pm[:3,:3]
_,graph=joint_graph(stage);by_child={j[1]:j for j in graph};joints={};contacts=[];gaps=[]
for parent,child,name,j0,j1,axis in graph:
    if not name.startswith('right_hand_') or not axis:continue
    m=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent))).T@j0
    joints[name]=dict(position=((m[:3,3]-pm[:3,3])@pm[:3,:3]).tolist(),axis=(pm[:3,:3].T@m[:3,:3]@np.eye(3)['XYZ'.index(axis)]).tolist(),cap_Nm=1.4)
for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot/right_hand')):
    if not prim.HasAPI(UsdPhysics.CollisionAPI):continue
    owner=prim
    while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
    shape=ConvexSurface(solid_points(prim,cache));distance,n=shape.query_signed(center);gap=distance-.06
    path=str(owner.GetPath());gaps.append(dict(path=str(prim.GetPath()),owner=path,gap_m=float(gap)))
    if abs(gap)>.001:continue
    ancestors=[];current=path
    while current!=palm:
        joint=by_child[current]
        if joint[2] in joints:ancestors.append(joint[2])
        current=joint[0]
    contacts.append(dict(point=((center-.06*n-pm[:3,3])@pm[:3,:3]).tolist(),normal=(n@pm[:3,:3]).tolist(),ancestors=ancestors,owner=path,gap_m=float(gap)))
assert len(contacts)>=3
rows=[]
for row in required['snapshots']:
    rotation=Rotation.from_quat(np.array(row['desired_palm_quaternion_wxyz'])[[1,2,3,0]])
    f=rotation.inv().apply(row['required_contact_force_world_N']);tau=rotation.inv().apply(row['required_contact_torque_world_Nm'])
    result=minimum_contact_torque_factor(contacts,joints,f,tau,center_local,friction=.9,cone_sides=32)
    rows.append(dict(time_s=row['time_s'],required_force_palm_N=f.tolist(),required_torque_palm_Nm=tau.tolist(),**result))
feasible=[r for r in rows if 'minimum_normalized_contact_moment' in r];worst=max(feasible,key=lambda r:r['minimum_normalized_contact_moment']) if feasible else None
report=dict(scope='Baseline initial contact geometry vs desired pre-release retained-ball wrench. Optimistic contact-only joint-moment LP; excludes finger inertia/gravity/drive compliance; not success or impossibility proof',source_arrays_or_timestamps_modified=False,input_scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),desired_wrench_sha256=hashlib.sha256(required_path.read_bytes()).hexdigest(),helper_sha256=hashlib.sha256(Path(__file__).with_name('contact_wrench_torque_budget.py').read_bytes()).hexdigest(),contacts=contacts,joints=joints,all_initial_hand_gaps=gaps,feasible_polygon_samples=len(feasible),total_samples=len(rows),worst_feasible_normalized_contact_moment=worst,samples=rows,task_acceptance=False)
out=ram/'sports607_baseline_retention_contact_budget_v1.json';out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(contacts=len(contacts),feasible=len(feasible),total=len(rows),worst=worst),indent=2))
