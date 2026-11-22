"""Derived mobile-base scene overlays; never overwrite canonical/source motion."""
from pathlib import Path
import argparse, hashlib, json, os
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, Sdf
from interaction_geometry import joint_graph, forward_kinematics
from fit_racket_scene_objects import matrix_pose

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[1];rows=json.loads((root/'motion_player/task_models/index.json').read_text())['samples'];reports=[]
for number in (605,606,607):
    row=next(x for x in rows if x['number']==number);source=root/row['scene']/'initial.usda';sha=hashlib.sha256(source.read_bytes()).hexdigest()
    spec=json.loads((root/row['scene']/'scene.json').read_text());q=spec['initial_joint_positions_rad']
    folder=a.output/str(number);folder.mkdir(parents=True,exist_ok=False);file=folder/'initial.usda'
    stage=Usd.Stage.CreateNew(str(file));stage.GetRootLayer().subLayerPaths=[os.path.relpath(source,folder).replace(os.sep,'/')]
    pelvis=stage.GetPrimAtPath('/World/Robot/pelvis');assert pelvis.HasAPI(UsdPhysics.RigidBodyAPI)
    old_roots=[p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    overrides={attr.GetName():(attr.GetTypeName(),attr.Get()) for p in old_roots for attr in p.GetAttributes() if attr.GetName().startswith('physxArticulation:') and attr.Get() is not None}
    for prim in old_roots:prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    anchor=stage.GetPrimAtPath('/World/Robot/TaskBaseAnchor');assert anchor.IsA(UsdPhysics.FixedJoint)
    UsdPhysics.Joint(anchor).CreateJointEnabledAttr(False)
    UsdPhysics.ArticulationRootAPI.Apply(pelvis);pelvis.AddAppliedSchema('PhysxArticulationAPI')
    for name,(type_name,value) in overrides.items():pelvis.CreateAttribute(name,type_name).Set(value)
    cache=UsdGeom.XformCache();root_pose=np.asarray(cache.GetLocalToWorldTransform(pelvis)).T
    _,graph=joint_graph(stage);poses=forward_kinematics(root_pose,graph,q)
    for path,pose in poses.items():matrix_pose(stage.GetPrimAtPath(path),pose);UsdGeom.Xformable(stage.GetPrimAtPath(path)).SetResetXformStack(True)
    initialized=[];collision_count=0
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(True);collision_count+=1
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and str(prim.GetPath()).startswith(('/World/Robot/','/World/Objects/')):
            body=UsdPhysics.RigidBodyAPI(prim);body.CreateRigidBodyEnabledAttr(True);body.CreateKinematicEnabledAttr(False)
        if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName() in q:
            name=prim.GetName();prim.AddAppliedSchema('PhysicsJointStateAPI:angular')
            prim.CreateAttribute('state:angular:physics:position',Sdf.ValueTypeNames.Float).Set(float(np.rad2deg(q[name])))
            prim.CreateAttribute('state:angular:physics:velocity',Sdf.ValueTypeNames.Float).Set(0.)
            if prim.HasAPI(UsdPhysics.DriveAPI,'angular'):UsdPhysics.DriveAPI(prim,'angular').CreateTargetPositionAttr(float(np.rad2deg(q[name])))
            initialized.append(name)
    world_joints=[];hand_object_constraints=[]
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):continue
        joint=UsdPhysics.Joint(prim)
        if not joint.GetJointEnabledAttr().Get():continue
        left=list(map(str,joint.GetBody0Rel().GetTargets()));right=list(map(str,joint.GetBody1Rel().GetTargets()))
        if not left or not right:world_joints.append(str(prim.GetPath()))
        if any('/Robot/' in x for x in left+right) and any('/Objects/' in x for x in left+right):hand_object_constraints.append(str(prim.GetPath()))
    assert not world_joints and not hand_object_constraints and len(initialized)>=29
    assert [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]==['/World/Robot/pelvis']
    assert not stage.GetCompositionErrors();stage.GetRootLayer().Save();assert hashlib.sha256(source.read_bytes()).hexdigest()==sha
    result=dict(id=number,status='STATIC_MOBILE_MODEL_STRUCTURE_CHECK_PASSED_NATIVE_TEST_PENDING',
        evidence_link=f'https://personarobotbench.zhanghaichao.xyz/proxy/8765/status700.html#clip-{number}',
        initial_scene=str(file),canonical_scene_sha256=sha,original_scene_modified=False,source_motion_or_timestamps_modified=False,
        articulation_root='/World/Robot/pelvis',enabled_world_attachment_joints=world_joints,hand_object_constraints=hand_object_constraints,
        initialized_joint_names=initialized,collision_enabled_count=collision_count,declared_initial_joint_positions_rad=q,
        initial_pose_provenance='Existing scene-declared initial pose, not a rewritten source-motion trajectory',
        task_success='NOT_VALIDATED',policy_tested=False)
    (folder/'model_report.json').write_text(json.dumps(result,indent=2));reports.append(result);print(number,len(initialized),'joints, mobile overlay',flush=True)
(a.output/'report.json').write_text(json.dumps(dict(status='STATIC_OVERLAYS_CREATED_NOT_POLICY_ACCEPTED',samples=reports),indent=2))
