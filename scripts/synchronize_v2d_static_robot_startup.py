"""Explicit static G1 initialization adapter; never loads a human trajectory.

Preserve existing drive targets, geometry, dynamics and baseline. Synchronize
USD joint state/body frames to those static targets before any physics starts.
This is not an authored motion, source replay or task/persona acceptance.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np


def author_world_poses(stage,poses):
    from pxr import UsdGeom,Gf
    memo={}
    def desired_parent_world(prim):
        path=str(prim.GetPath())
        if path in poses:return np.asarray(poses[path])
        if prim.IsPseudoRoot():return np.eye(4)
        if path in memo:return memo[path]
        xf=UsdGeom.Xformable(prim)
        local=np.asarray(xf.GetLocalTransformation()).T if xf else np.eye(4)
        value=local if xf and xf.GetResetXformStack() else desired_parent_world(prim.GetParent())@local
        memo[path]=value;return value
    local={path:np.linalg.inv(desired_parent_world(stage.GetPrimAtPath(path).GetParent()))@np.asarray(matrix) for path,matrix in poses.items()}
    for path,matrix in local.items():
        xf=UsdGeom.Xformable(stage.GetPrimAtPath(path))
        xf.MakeMatrixXform().Set(Gf.Matrix4d(matrix.T.tolist()));xf.SetResetXformStack(False)


def assert_static_robot(robot):
    from pxr import Usd
    if any(a.GetNumTimeSamples() for p in Usd.PrimRange(robot) for a in p.GetAttributes()):
        raise ValueError('Static initializer refuses animated robot attributes')


def adapt(scene,output,family):
    from pxr import Usd,UsdGeom,UsdPhysics,Sdf,Gf
    from scipy.spatial.transform import Rotation
    from interaction_geometry import joint_graph,forward_kinematics
    from v2d_arctic_policy_reference import verify_inputs,declare_binding
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    scene=Path(scene).resolve(strict=True);build=json.loads((scene.parent/'build.json').read_text());verify_inputs(build,family)
    if sha(scene)!=build['output_scene_sha256']:raise ValueError('Input scene binding differs')
    stage=Usd.Stage.Open(Usd.Stage.Open(str(scene)).Flatten());robot=stage.GetPrimAtPath('/World/Robot')
    if UsdGeom.GetStageMetersPerUnit(stage)!=1 or UsdGeom.GetStageUpAxis(stage)!='Z':raise ValueError('Meters/Z-up required')
    assert_static_robot(robot)
    joints=[p for p in Usd.PrimRange(robot) if p.IsA(UsdPhysics.RevoluteJoint)]
    if len(joints)!=43:raise ValueError('Complete43joint G1 required')
    root,graph=joint_graph(stage);q={};state_errors=[]
    for p in joints:
        d=UsdPhysics.DriveAPI.Get(p,'angular');value=float(d.GetTargetPositionAttr().Get() or 0.)
        if abs(float(d.GetTargetVelocityAttr().Get() or 0.))>1e-9:raise ValueError('Static initialization requires zero existing drive velocities')
        joint=UsdPhysics.RevoluteJoint(p)
        if not float(joint.GetLowerLimitAttr().Get())-1e-6<=value<=float(joint.GetUpperLimitAttr().Get())+1e-6:raise ValueError('Existing target outside physical bounds')
        q[p.GetName()]=float(np.deg2rad(value));old=p.GetAttribute('state:angular:physics:position').Get()
        if old is not None:state_errors.append(abs(float(np.deg2rad(old-value))))
    poses=forward_kinematics(root,graph,q);cache=UsdGeom.XformCache();errors=[]
    for path,wanted in poses.items():
        actual=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T
        errors.append([float(np.linalg.norm(actual[:3,3]-wanted[:3,3])),float(Rotation.from_matrix(actual[:3,:3].T@wanted[:3,:3]).magnitude())])
    bodies=[p for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    allowed={path+'.'+name for path in poses for name in ('xformOpOrder','xformOp:transform')}
    allowed|={str(p.GetPath())+'.'+name for p in joints for name in ('state:angular:physics:position','state:angular:physics:velocity')}
    allowed|={str(p.GetPath())+'.'+name for p in bodies for name in ('physics:velocity','physics:angularVelocity')}
    frozen={str(a.GetPath()):a.Get() for p in stage.Traverse() for a in p.GetAttributes() if str(a.GetPath()) not in allowed}
    author_world_poses(stage,poses)
    feet=[p for p in Usd.PrimRange(robot,Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.CollisionAPI) and any('/'+side+'_ankle_roll_link/' in str(p.GetPath()) for side in ('left','right'))]
    if not feet:raise ValueError('Missing foot collision geometry')
    bounds=lambda:UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy','guide'],False,True)
    cache=bounds();floor=float(cache.ComputeWorldBound(stage.GetPrimAtPath('/World/Floor')).ComputeAlignedBox().GetMax()[2])
    sole=min(float(cache.ComputeWorldBound(p).ComputeAlignedBox().GetMin()[2]) for p in feet)
    delta=floor+.004-sole;root[2,3]+=delta;poses=forward_kinematics(root,graph,q);author_world_poses(stage,poses)
    for p in joints:
        p.CreateAttribute('state:angular:physics:position',Sdf.ValueTypeNames.Float).Set(float(np.rad2deg(q[p.GetName()])))
        p.CreateAttribute('state:angular:physics:velocity',Sdf.ValueTypeNames.Float).Set(0.)
    for p in bodies:
        api=UsdPhysics.RigidBodyAPI(p);api.CreateVelocityAttr(Gf.Vec3f(0));api.CreateAngularVelocityAttr(Gf.Vec3f(0))
    after={str(a.GetPath()):a.Get() for p in stage.Traverse() for a in p.GetAttributes() if str(a.GetPath()) not in allowed}
    if after!=frozen:raise ValueError('Changed data beyond explicit static initialization properties')
    cache=UsdGeom.XformCache()
    residual=max(float(np.max(np.abs(np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T-matrix))) for path,matrix in poses.items())
    final_sole=min(float(bounds().ComputeWorldBound(p).ComputeAlignedBox().GetMin()[2]) for p in feet)
    if residual>1e-6 or abs(final_sole-floor-.004)>1e-6:raise ValueError('Static FK/floor consistency failed')
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False);target=out/'initial.usdc';stage.Export(str(target))
    if sha(scene)!=build['output_scene_sha256']:raise ValueError('Input scene changed')
    build.update(status='STATIC_ROBOT_STARTUP_SYNCHRONIZED_NOT_PHYSICALLY_ACCEPTED',parent_scene=str(scene),parent_scene_sha256=sha(scene),
        output_scene_sha256=sha(target),startup_adapter_sha256=sha(Path(__file__)),source_geometry_points_preserved=True,
        static_drive_targets_preserved=True,all_other_scene_attributes_preserved=True,
        input_robot_animated_attributes_refused=True,body_poses_authored_as_parent_relative_transforms=True,
        maximum_initial_body_position_error_m=max(e[0] for e in errors),maximum_initial_body_rotation_error_rad=max(e[1] for e in errors),
        maximum_initial_state_drive_error_rad=max(state_errors or [0.]),final_body_transform_residual=residual,
        initial_root_height_adjustment_m=delta,initial_foot_clearance_m=.004,
        usd_joint_states_synchronized_to_existing_static_drives=True,initial_rigid_and_joint_velocities_zero=True,
        original_motion_loaded=False,original_motion_modified=False,source_motion_modified=False,
        only_initial_object_transform_edited=False,only_initial_workstation_transforms_edited=False,robot_subtree_unchanged_relative_to_parent=False,
        only_initial_robot_arm_pose_edited=False,only_static_robot_startup_properties_edited=True,
        captured_query_initial_state_preserved=False,policy_binding_status='EXPLICIT_SOURCE_BOUND_STARTUP_VARIANT_NOT_ACCEPTED')
    (out/'build.json').write_text(json.dumps(build,indent=2)+'\n')
    (out/'articulated_policy_environment_binding.json').write_text(json.dumps(declare_binding(target,family),indent=2)+'\n')
    return build


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('scene','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--family',choices=('laptop','ketchup','capsulemachine','box'),required=True)
    a=p.parse_args();r=adapt(a.scene,a.output,a.family)
    print(json.dumps({k:r[k] for k in ('status','output_scene_sha256','maximum_initial_body_position_error_m','maximum_initial_state_drive_error_rad','final_body_transform_residual','initial_root_height_adjustment_m')}))
