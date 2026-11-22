"""USD helpers adapted from the repository scene builder; geometry-only imports."""
import math
from pathlib import Path
from pxr import Gf,Sdf,Usd,UsdGeom,UsdLux,UsdPhysics,UsdShade
ROOT=OUT=CONFIG=read_config=None
COLORS={"white":(.93,.94,.94),"metal":(.16,.20,.23),"silver":(.62,.69,.73),"floor":(.55,.65,.66),"wall":(.84,.90,.88),"teal":(.06,.39,.41),"blue":(.10,.35,.72),"green":(.10,.49,.29),"orange":(.94,.40,.10),"lavender":(.57,.35,.76),"yellow":(.93,.75,.12)}
def xform(stage, path, pos=(0, 0, 0), orientation=(1, 0, 0, 0)):
    obj = UsdGeom.Xform.Define(stage, path)
    obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
    obj.AddOrientOp().Set(Gf.Quatf(orientation[0], Gf.Vec3f(*orientation[1:])))
    return obj

def finish_shape(stage, shape, color, collision=False):
    prim = shape.GetPrim()
    shape.CreateDisplayColorAttr([Gf.Vec3f(*COLORS[color])])
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(stage.GetPrimAtPath(f"/World/Looks/{color}")))
    if collision:
        UsdPhysics.CollisionAPI.Apply(prim)
        prim.AddAppliedSchema("PhysxCollisionAPI")
        prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.002)
        prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
        UsdShade.MaterialBindingAPI(prim).Bind(UsdShade.Material(stage.GetPrimAtPath("/World/Looks/Contact")), materialPurpose="physics")
    return shape

def cube(stage, path, pos, size, color, collision=False, yaw=0):
    obj = UsdGeom.Cube.Define(stage, path)
    obj.CreateSizeAttr(1)
    obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if yaw:
        obj.AddRotateZOp().Set(yaw)
    obj.AddScaleOp().Set(Gf.Vec3f(*size))
    return finish_shape(stage, obj, color, collision)

def cylinder(stage, path, pos, radius, height, color, collision=False, axis="Z"):
    obj = UsdGeom.Cylinder.Define(stage, path)
    obj.CreateRadiusAttr(radius)
    obj.CreateHeightAttr(height)
    obj.CreateAxisAttr(axis)
    obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
    return finish_shape(stage, obj, color, collision)

def rigid(stage, path, position, mass, orientation=(1, 0, 0, 0)):
    body = xform(stage, path, position, orientation)
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim()).CreateRigidBodyEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(mass)
    body.GetPrim().AddAppliedSchema("PhysxRigidBodyAPI")
    body.GetPrim().CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
    body.GetPrim().CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(16)
    return body

def camera(stage,path,eye,target,up=(0,0,1)):
    cam = UsdGeom.Camera.Define(stage,path)
    cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(*up)).GetInverse())
    cam.CreateFocalLengthAttr(35)
    cam.CreateClippingRangeAttr(Gf.Vec2f(.01,100))

def compose_robot():
    stage = Usd.Stage.CreateNew(str(OUT/(CONFIG["scene_name"]+"_g1.usda")))
    stage.GetRootLayer().subLayerPaths = [CONFIG["scene_name"]+".usda"]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.SetStageUpAxis(stage,"Z")
    UsdGeom.SetStageMetersPerUnit(stage,1)
    robot = UsdGeom.Xform.Define(stage,"/World/Robot")
    for name,value in (("left_hand","ThreeFinger"),("right_hand","ThreeFinger"),("Physics","PhysX"),("Sensor","None"),("Thor","None")):
        robot.GetPrim().GetVariantSets().AddVariantSet(name).SetVariantSelection(value)
    robot.GetPrim().GetReferences().AddReference("../assets/vendor/Isaac/Robots/Unitree/G1/g1.usd")
    mount = CONFIG["robot_mount"]
    q = mount["orientation_wxyz"]
    matrix = Gf.Matrix4d().SetRotate(Gf.Quatd(q[0],Gf.Vec3d(*q[1:])))
    matrix.SetTranslateOnly(Gf.Vec3d(*mount["position"]))
    robot.MakeMatrixXform().Set(matrix)
    anchor = UsdPhysics.FixedJoint.Define(stage,"/World/Robot/TaskBaseAnchor")
    anchor.CreateBody1Rel().SetTargets(["/World/Robot/pelvis"])
    anchor.CreateLocalPos0Attr(Gf.Vec3f(*mount["position"]))
    anchor.CreateLocalRot0Attr(Gf.Quatf(q[0],Gf.Vec3f(*q[1:])))
    anchor.CreateLocalPos1Attr(Gf.Vec3f(0,0,0))
    anchor.CreateLocalRot1Attr(Gf.Quatf(1))
    for prim in Usd.PrimRange(robot.GetPrim()):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    # Isaac 5.1's Fabric renderer can omit nested instance-proxy G1 visuals from
    # the 6.0-origin asset. Author local non-instanceable overrides; vendor bytes
    # and mesh references remain unchanged, and all 43 joints remain articulated.
    for prim in list(Usd.PrimRange(robot.GetPrim())):
        if prim.IsInstance():prim.SetInstanceable(False)
    UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
    for prim in Usd.PrimRange(robot.GetPrim()):
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        import re
        target = 0.0
        for pattern,value in read_config("robot.json")["home_joint_positions_rad"].items():
            if re.fullmatch(pattern,prim.GetName()):
                target = math.degrees(value)
        drive = UsdPhysics.DriveAPI(prim,"angular")
        if drive:
            drive.GetTargetPositionAttr().Set(target)
    stage.GetRootLayer().Save()

def apply_reference(stage,persona):
    for name,target in read_config("reference_goals.json")[persona].items():
        cfg = CONFIG["objects"][name]
        path = cfg.get("placement_path",cfg["prim_path"])
        prim = stage.OverridePrim(path)
        prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*target["position"]))
        q = target["orientation_wxyz"]
        prim.GetAttribute("xformOp:orient").Set(Gf.Quatf(q[0],Gf.Vec3f(*q[1:])))
        for key,angle in target.get("fold_angles_rad",{}).items():
            joint_cfg = cfg["fold_joints"][key]
            axis = {"X":Gf.Vec3f(1,0,0),"Y":Gf.Vec3f(0,1,0)}[joint_cfg["axis"]]
            q = Gf.Quatf(math.cos(angle/2),axis*math.sin(angle/2))
            stage.OverridePrim(joint_cfg["link_path"]).GetAttribute("xformOp:orient").Set(q)
            # PhysX initializes articulation DOFs at zero unless JointStateAPI is authored.
            joint = stage.OverridePrim(cfg["placement_path"]+"/Joints/"+key)
            joint.AddAppliedSchema("PhysicsJointStateAPI:angular")
            joint.CreateAttribute("state:angular:physics:position",Sdf.ValueTypeNames.Float,custom=False).Set(math.degrees(angle))
            joint.CreateAttribute("state:angular:physics:velocity",Sdf.ValueTypeNames.Float,custom=False).Set(0.0)

def configure(root):
    global ROOT, OUT, CONFIG, read_config
    ROOT = Path(root)
    OUT = ROOT / "scenes"
    read_config = lambda name: __import__("json").loads((ROOT / "config" / name).read_text())
    CONFIG = read_config("task.json")
