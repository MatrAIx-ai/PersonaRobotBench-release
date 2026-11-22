"""Offline-authored physical proxies and G1 composition for the whiteboard reset package."""
import json
import math
import re
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
from .common import read


def prepare(stage, root, config):
    bindings = {}
    # Marks are visual state, never obstacles to eraser/board contact.
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Marks')):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            prim.RemoveAPI(UsdPhysics.CollisionAPI)
        if prim.IsA(UsdGeom.Gprim):
            UsdGeom.Gprim(prim).CreateDisplayOpacityAttr([1.])
    # Board surface coincides with the configured mark/contact plane.
    stage.GetPrimAtPath('/World/Board').GetAttribute('xformOp:translate').Set(Gf.Vec3d(*config.get('board',{'center':[-.1,.4,.81]})['center']))
    stage.GetPrimAtPath('/World/Regions/holder').GetAttribute('xformOp:translate').Set(Gf.Vec3d(config['regions']['holder']['center'][0],config['regions']['holder']['center'][1],.805))

    # Contact reporting is authored on all rigid actors; no PhysX import needed offline.
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.AddAppliedSchema('PhysxRigidBodyAPI')
            prim.CreateAttribute('physxRigidBody:sleepThreshold', Sdf.ValueTypeNames.Float).Set(0.)
            prim.AddAppliedSchema('PhysxContactReportAPI')
            prim.CreateAttribute('physxContactReport:threshold', Sdf.ValueTypeNames.Float).Set(0.)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            prim.AddAppliedSchema('PhysxCollisionAPI')
            prim.CreateAttribute('physxCollision:contactOffset', Sdf.ValueTypeNames.Float).Set(.0005)
            prim.CreateAttribute('physxCollision:restOffset', Sdf.ValueTypeNames.Float).Set(0.)
    (root/'config/runtime.json').write_text(json.dumps({'measurements':bindings},indent=2)+'\n')


def compose_robot(root, config):
    robot_config = read(root, 'robot.json')
    stage = Usd.Stage.CreateNew(str(root/'scenes'/(config['scene_name']+'_g1.usda')))
    stage.GetRootLayer().subLayerPaths = [config['scene_name']+'.usda']
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
    UsdGeom.SetStageMetersPerUnit(stage,1); UsdGeom.SetStageUpAxis(stage,'Z')
    robot = UsdGeom.Xform.Define(stage,'/World/Robot')
    for name, value in [('left_hand','ThreeFinger'),('right_hand','ThreeFinger'),('Physics','PhysX'),('Sensor','None'),('Thor','None')]:
        robot.GetPrim().GetVariantSets().AddVariantSet(name).SetVariantSelection(value)
    robot.GetPrim().GetReferences().AddReference('../../shared_desk/assets/vendor'+robot_config['asset_relative_path'])
    mount = robot_config['mount']; q = mount['orientation_wxyz']
    matrix = Gf.Matrix4d().SetRotate(Gf.Quatd(q[0],Gf.Vec3d(*q[1:])))
    matrix.SetTranslateOnly(Gf.Vec3d(*mount['position'])); robot.MakeMatrixXform().Set(matrix)
    anchor = UsdPhysics.FixedJoint.Define(stage,'/World/Robot/TaskBaseAnchor')
    anchor.CreateBody1Rel().SetTargets(['/World/Robot/pelvis'])
    anchor.CreateLocalPos0Attr(Gf.Vec3f(*mount['position'])); anchor.CreateLocalPos1Attr(Gf.Vec3f(0))
    anchor.CreateLocalRot0Attr(Gf.Quatf(q[0],Gf.Vec3f(*q[1:]))); anchor.CreateLocalRot1Attr(Gf.Quatf(1))
    for prim in Usd.PrimRange(robot.GetPrim()):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI): prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.AddAppliedSchema('PhysxContactReportAPI')
            prim.CreateAttribute('physxContactReport:threshold',Sdf.ValueTypeNames.Float).Set(0.)
        if prim.IsA(UsdPhysics.RevoluteJoint):
            target = 0.
            for pattern, value in robot_config['home_joint_positions_rad'].items():
                if re.fullmatch(pattern,prim.GetName()): target = math.degrees(value)
            drive = UsdPhysics.DriveAPI(prim,'angular')
            if drive: drive.GetTargetPositionAttr().Set(target)
    UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
    stage.GetRootLayer().Save()


def reference_mechanics(stage, config, goals):
    return
