"""Build the portable USD environment, G1 composition, and persona reference layers."""
import math
from pathlib import Path
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
from task_logic import ROOT, CONFIG, read_config
from geometry import rounded_box

OUT = ROOT / "scenes"
PALETTE = {
    "wood": (0.58, 0.38, 0.22), "white": (0.90, 0.90, 0.86),
    "metal": (0.18, 0.22, 0.25), "black": (0.055, 0.065, 0.075),
    "teal": (0.10, 0.58, 0.56), "blue": (0.14, 0.34, 0.72),
    "orange": (0.85, 0.38, 0.12), "brown": (0.25, 0.11, 0.045),
    "silver": (0.65, 0.70, 0.73), "floor": (0.72, 0.76, 0.79),
    "glass": (0.62, 0.82, 0.92), "red": (0.72, 0.10, 0.12),
    "green": (0.12, 0.55, 0.25), "purple": (0.42, 0.20, 0.65),
}


def xform(stage, path, pos=(0, 0, 0), orientation=(1, 0, 0, 0)):
    obj = UsdGeom.Xform.Define(stage, path)
    obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
    obj.AddOrientOp().Set(Gf.Quatf(orientation[0], Gf.Vec3f(*orientation[1:])))
    return obj


def finish_shape(stage, shape, color, collision=False):
    prim = shape.GetPrim()
    shape.CreateDisplayColorAttr([Gf.Vec3f(*PALETTE[color])])
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(stage.GetPrimAtPath("/World/Looks/" + color)))
    if collision:
        UsdPhysics.CollisionAPI.Apply(prim)
        prim.AddAppliedSchema("PhysxCollisionAPI")
        prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.002)
        prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
        UsdShade.MaterialBindingAPI(prim).Bind(
            UsdShade.Material(stage.GetPrimAtPath("/World/Looks/Contact")), materialPurpose="physics"
        )
    return shape


def cube(stage, path, pos, size, color, collision=False):
    obj = UsdGeom.Cube.Define(stage, path)
    obj.CreateSizeAttr(1)
    obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
    obj.AddScaleOp().Set(Gf.Vec3f(*size))
    return finish_shape(stage, obj, color, collision)


def cylinder(stage, path, pos, radius, height, color, collision=False, axis="Z"):
    obj = UsdGeom.Cylinder.Define(stage, path)
    obj.CreateRadiusAttr(radius)
    obj.CreateHeightAttr(height)
    obj.CreateAxisAttr(axis)
    obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
    return finish_shape(stage, obj, color, collision)


def rigid(stage, path, position, mass, orientation=(1, 0, 0, 0), disable_gravity=False):
    body = xform(stage, path, position, orientation)
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim()).CreateRigidBodyEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(mass)
    body.GetPrim().AddAppliedSchema("PhysxRigidBodyAPI")
    body.GetPrim().CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
    body.GetPrim().CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(16)
    if disable_gravity:
        body.GetPrim().CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(True)
    return body


def table(stage, path, width, depth, surface, center_y):
    xform(stage, path)
    cube(stage, path + "/Top", (0, center_y, surface - 0.025), (width, depth, 0.05), "wood", True)
    for i, (x, y) in enumerate(((-width/2+.07, center_y-depth/2+.07), (width/2-.07, center_y-depth/2+.07),
                                (-width/2+.07, center_y+depth/2-.07), (width/2-.07, center_y+depth/2-.07))):
        cube(stage, path + f"/Leg{i}", (x, y, (surface-.05)/2), (.055, .055, surface-.05), "metal", True)




def lift_table_scene(stage):
    xform(stage, "/World/LiftTable")
    cfg = CONFIG["objects"]["tabletop"]
    top = rigid(stage, cfg["prim_path"], cfg["initial_position"], cfg["mass"], disable_gravity=True)
    rounded_box(stage, cfg["prim_path"] + "/Slab", (0, 0, 0), cfg["size"], "wood", radius=.035, bevel=.006, collision=True)
    # Outer sleeves stop below the lowest tabletop; inner sleeves move with it.
    for i, x in enumerate((-.39, .39)):
        rounded_box(stage, f"/World/LiftTable/Foot{i}", (x, .25, .0375), (.16, .65, .065), "metal", radius=.04, collision=True)
        for j, y in enumerate((-.005, .505)):
            cube(stage, f"/World/LiftTable/RubberPad{i}_{j}", (x, y, .006), (.12, .09, .012), "black", True)
        rounded_box(stage, f"/World/LiftTable/OuterSleeve{i}", (x, .25, .33), (.09, .095, .53), "metal", radius=.012)
        rounded_box(stage, f"/World/LiftTable/SleeveCollar{i}", (x, .25, .5915), (.099, .104, .02), "black", radius=.012)
        rounded_box(stage, cfg["prim_path"] + f"/InnerSleeve{i}", (x, 0, -.30), (.062, .067, .50), "silver", radius=.008)
        rounded_box(stage, cfg["prim_path"] + f"/MountBracket{i}", (x, 0, -.0475), (.12, .43, .035), "metal", radius=.012)
    cube(stage, cfg["prim_path"] + "/Crossbar", (0, .06, -.065), (.79, .055, .055), "metal")
    cube(stage, cfg["prim_path"] + "/ControlPanel", (.42, -.31, -.055), (.17, .055, .05), "black", True)
    cube(stage, cfg["prim_path"] + "/UpButton", (.39, -.342, -.055), (.035, .012, .025), "green")
    cube(stage, cfg["prim_path"] + "/DownButton", (.45, -.342, -.055), (.035, .012, .025), "red")
    joint = UsdPhysics.PrismaticJoint.Define(stage, "/World/LiftTable/HeightJoint")
    joint.CreateBody1Rel().SetTargets([top.GetPath()])
    joint.CreateAxisAttr("Z")
    joint.CreateLocalPos0Attr(Gf.Vec3f(*cfg["initial_position"]))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    joint.CreateLocalRot0Attr(Gf.Quatf(1))
    joint.CreateLocalRot1Attr(Gf.Quatf(1))
    initial_surface = cfg["initial_position"][2] + cfg["size"][2]/2
    lower, upper = CONFIG["mechanical_height_limits_m"]
    joint.CreateLowerLimitAttr(lower - initial_surface)
    joint.CreateUpperLimitAttr(upper - initial_surface)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateTypeAttr("force")
    drive.CreateTargetPositionAttr(0.0)
    drive.CreateStiffnessAttr(50000.0)
    drive.CreateDampingAttr(1000.0)
    drive.CreateMaxForceAttr(5000.0)




def camera(stage, path, eye, target, up=(0, 0, 1)):
    cam = UsdGeom.Camera.Define(stage, path)
    cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*up)).GetInverse())
    cam.CreateFocalLengthAttr(CONFIG['preview_camera'].get('focal_length_mm', 35))
    cam.CreateHorizontalApertureAttr(24)
    cam.CreateVerticalApertureAttr(15)
    cam.CreateClippingRangeAttr(Gf.Vec2f(.01, 100))


def build_environment():
    OUT.mkdir(exist_ok=True)
    stage = Usd.Stage.CreateNew(str(OUT / (CONFIG["scene_name"] + ".usda")))
    world = xform(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    stage.SetTimeCodesPerSecond(120)
    stage.GetRootLayer().customLayerData = {
        "task_id": CONFIG["task_id"], "instruction": CONFIG["instruction"],
        "initial_state": "Identical for both personas; preferences supplied by the task adapter.",
    }
    xform(stage, "/World/Looks")
    for name, color in PALETTE.items():
        mat = UsdShade.Material.Define(stage, "/World/Looks/" + name)
        shader = UsdShade.Shader.Define(stage, str(mat.GetPath()) + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.4)
        if name == "glass":
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(.45)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    material = UsdShade.Material.Define(stage, "/World/Looks/Contact")
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(.8)
    physics.CreateDynamicFrictionAttr(.65)
    physics.CreateRestitutionAttr(0)
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    scene.GetPrim().AddAppliedSchema("PhysxSceneAPI")
    scene.GetPrim().CreateAttribute("physxScene:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
    scene.GetPrim().CreateAttribute("physxScene:enableGPUDynamics", Sdf.ValueTypeNames.Bool).Set(False)
    cube(stage, "/World/Floor", (0, 0, -.025), (4, 4, .05), "floor", True)
    xform(stage, "/World/Objects")
    lift_table_scene(stage)
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Ambient")
    dome.CreateIntensityAttr(650)
    light = UsdLux.RectLight.Define(stage, "/World/Lights/Key")
    light.CreateIntensityAttr(1800)
    light.CreateWidthAttr(2)
    light.CreateHeightAttr(2)
    light.AddTranslateOp().Set(Gf.Vec3d(.3, -.5, 2.7))
    cam = CONFIG["preview_camera"]
    camera(stage, "/World/Cameras/Overview", cam["position"], cam["target"])
    camera(stage, "/World/Cameras/TopDown", (0, 0, 3.2), (0, 0, .6), (0, 1, 0))
    stage.GetRootLayer().Save()


def compose_robot():
    stage = Usd.Stage.CreateNew(str(OUT / (CONFIG["scene_name"] + "_g1.usda")))
    stage.GetRootLayer().subLayerPaths = [CONFIG["scene_name"] + ".usda"]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    robot = UsdGeom.Xform.Define(stage, "/World/Robot")
    for name, value in (("left_hand", "ThreeFinger"), ("right_hand", "ThreeFinger"), ("Physics", "PhysX"), ("Sensor", "None"), ("Thor", "None")):
        robot.GetPrim().GetVariantSets().AddVariantSet(name).SetVariantSelection(value)
    robot.GetPrim().GetReferences().AddReference("../assets/vendor/Isaac/Robots/Unitree/G1/g1.usd")
    mount = CONFIG["robot_mount"]
    q = mount["orientation_wxyz"]
    matrix = Gf.Matrix4d().SetRotate(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
    matrix.SetTranslateOnly(Gf.Vec3d(*mount["position"]))
    robot.MakeMatrixXform().Set(matrix)
    anchor = UsdPhysics.FixedJoint.Define(stage, "/World/Robot/TaskBaseAnchor")
    anchor.CreateBody1Rel().SetTargets(["/World/Robot/pelvis"])
    anchor.CreateLocalPos0Attr(Gf.Vec3f(*mount["position"]))
    anchor.CreateLocalRot0Attr(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))
    anchor.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    anchor.CreateLocalRot1Attr(Gf.Quatf(1))
    for prim in Usd.PrimRange(robot.GetPrim()):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
    for prim in Usd.PrimRange(robot.GetPrim()):
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        import re
        target = 0.0
        for pattern, value in read_config("robot.json")["home_joint_positions_rad"].items():
            if re.fullmatch(pattern, prim.GetName()):
                target = math.degrees(value)
        drive = UsdPhysics.DriveAPI(prim, "angular")
        if drive:
            drive.GetTargetPositionAttr().Set(target)
    stage.GetRootLayer().Save()


def apply_reference(stage, persona):
    for name, target in read_config("reference_goals.json")[persona].items():
        prim = stage.OverridePrim(CONFIG["objects"][name]["prim_path"])
        prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*target["position"]))
        q = target["orientation_wxyz"]
        prim.GetAttribute("xformOp:orient").Set(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))
    if CONFIG["task_type"] == "lift_table":
        # The reference fixture authors the actuator setpoint that corresponds
        # to its tabletop pose. The regular task starts at target position 0.
        target = read_config("reference_goals.json")[persona]["tabletop"]
        joint = stage.OverridePrim("/World/LiftTable/HeightJoint")
        initial_z = CONFIG["objects"]["tabletop"]["initial_position"][2]
        drive = UsdPhysics.DriveAPI(joint, "linear")
        drive.GetTargetPositionAttr().Set(target["position"][2] - initial_z)


def build():
    build_environment()
    compose_robot()
    for persona in ("A", "B"):
        stage = Usd.Stage.CreateNew(str(OUT / ("goal_" + persona + ".usda")))
        stage.GetRootLayer().subLayerPaths = [CONFIG["scene_name"] + "_g1.usda"]
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        stage.GetRootLayer().customLayerData = {
            "preview_only": True, "persona": persona,
            "note": "Directly authored example arrangement; not an executed robot policy.",
        }
        apply_reference(stage, persona)
        stage.GetRootLayer().Save()
    print("Built", CONFIG["title"], "in", OUT)


if __name__ == "__main__":
    build()
