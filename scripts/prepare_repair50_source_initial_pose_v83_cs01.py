"""Private geometry preview of source key0 plus explicit inferred wrist/fingers.

No source edit, object actuation, pose constraint, size/material change or score.
Preview poses are not a replacement trajectory; execution must load adapters.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics
from fit_sports_initial_contact import source_for
from interaction_geometry import joint_graph, forward_kinematics, author_pose
from inferred_wrist_adapter import load_adapter
from inferred_finger_adapter import load_adapter as load_fingers

p=argparse.ArgumentParser()
p.add_argument('--number',type=int,choices=[605,606,607],required=True)
p.add_argument('--wrists',type=Path,required=True)
p.add_argument('--fingers',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
root=Path(__file__).resolve().parents[1]
source,source_path,digest=source_for(a.number)
wrists,wrist_record=load_adapter(a.wrists,source,digest,a.number)
fingers,finger_record=load_fingers(a.fingers,source,digest,a.number)
dependencies={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (source_path,a.wrists,a.fingers)}
row=next(r for r in json.loads((root/'motion_player/task_models/index.json').read_text())['samples'] if r['number']==a.number)
asset=root/row['scene']/'initial.usda'
stage=Usd.Stage.Open(Usd.Stage.Open(str(asset)).Flatten())
_,graph=joint_graph(stage)
spec=json.loads((asset.parent/'scene.json').read_text())
body={}
for j,name in enumerate(source['g1_link_names']):
    path='/World/Robot/'+name
    assert stage.GetPrimAtPath(path),path
    m=np.eye(4)
    m[:3,:3]=Rotation.from_quat(source['g1_quaternions_wxyz'][0,j][[1,2,3,0]]).as_matrix()
    m[:3,3]=source['g1_positions_m'][0,j]
    body[path]=m
refs={**spec['initial_joint_positions_rad'],**dict(zip(source['joint_names'],source['joint_positions_rad'][0])),**wrists[0],**fingers[0]}
for path,m in forward_kinematics(body['/World/Robot/pelvis'],graph,refs).items():
    body.setdefault(path,m)
for side in ('left','right'):
    elbow='/World/Robot/'+side+'_elbow_link'
    chain=[j for j in graph if j[2].startswith(side+'_wrist_') or j[1].startswith('/World/Robot/'+side+'_hand/')]
    body.update(forward_kinematics(body[elbow],chain,refs,elbow))
author_pose(stage,body)
cache=UsdGeom.XformCache()
assert all(np.allclose(np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T,m,atol=1e-9,rtol=0) for path,m in body.items())
stand=stage.GetPrimAtPath('/World/Supports/equipment_stand')
if stand:stand.SetActive(False)
ball=stage.GetPrimAtPath('/World/Objects/basketball')
sphere=next(q for q in Usd.PrimRange(ball) if q.IsA(UsdGeom.Sphere))
radius=float(UsdGeom.Sphere(sphere).GetRadiusAttr().Get())
mass=float(UsdPhysics.MassAPI(ball).GetMassAttr().Get())
assert abs(radius-.105)<1e-8 and abs(mass-.6)<1e-6
colliders=[{'path':str(q.GetPath()),'enabled':UsdPhysics.CollisionAPI(q).GetCollisionEnabledAttr().Get() is not False}
           for q in stage.Traverse() if q.HasAPI(UsdPhysics.CollisionAPI)]
assert all(x['enabled'] for x in colliders if x['path'].startswith('/World/Objects/'))
assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==s for path,s in dependencies.items())
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'preparer_snapshot.py').write_bytes(Path(__file__).read_bytes())
destination=a.output/'initial.usdc'
assert stage.GetRootLayer().Export(str(destination))
report={'number':a.number,'source_motion_sha256':digest,'dependencies':dependencies,
        'native_first_time_s':float(source['target_times_seconds'][0]),
        'native_clock_sha256':hashlib.sha256(source['target_times_seconds'].tobytes()).hexdigest(),
        'source_body23_preserved':True,'source_arrays_and_timestamps_modified':False,
        'preview_uses_explicit_inferred_wrists_and_fingers':True,
        'original_object_radius_m':radius,'original_object_mass_kg':mass,
        'objects_or_materials_changed':False,'equipment_stand_inactive_for_in_hand_fit':True,
        'colliders':colliders,'scene_sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),
        'status':'INITIAL_KEY_PREVIEW_ONLY_NOT_EXECUTABLE_PACKAGE_OR_TASK_SUCCESS'}
(a.output/'report.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in ('dependencies','colliders')}),flush=True)
