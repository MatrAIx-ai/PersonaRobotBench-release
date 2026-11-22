"""Build the portable USD environment, G1 composition, and persona reference layers."""
import math
from pathlib import Path
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
from task_logic import ROOT, CONFIG, read_config
from geometry import rounded_box, rod, sphere, tube, outline_tube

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


def glass_scene(stage):
    # A continuous countertop supports both the cabinet and the drying tree.
    table(stage, "/World/Staging", 1.45, 1.16, .72, 0)
    xform(stage, "/World/Storage")
    # Open cabinet on the right.
    rounded_box(stage, "/World/Storage/CabinetShelf", (.41, .345, .7375), (.44, .40, .035), "wood", collision=True)
    cube(stage, "/World/Storage/CabinetBack", (.41, .555, .96), (.44, .025, .48), "white", True)
    for i, x in enumerate((.18, .64)):
        cube(stage, f"/World/Storage/CabinetSide{i}", (x, .345, .96), (.025, .40, .48), "white", True)
    rounded_box(stage, "/World/Storage/CabinetTop", (.41, .345, 1.20), (.48, .44, .035), "wood", collision=True)
    rack = "/World/Storage/Rack"
    xform(stage, rack)
    cylinder(stage, rack + "/WeightedBase", (-.40, .34, .731), .16, .022, "wood", True)
    outline_tube(stage, rack + "/BaseTrim", (-.40, .34, .739), (.235, .235), .116, .003, "metal")
    rod(stage, rack + "/Trunk", (-.40, .36, .742), (-.40, .36, 1.20), .013, "metal", True)
    sphere(stage, rack + "/Finial", (-.40, .36, 1.20), .020, "wood")
    # Each branch ends in a cup platform. The front, low platform is the target.
    for i, (cx, cy, surface, trunk_z) in enumerate(((-.40, .18, .86, .82),
            (-.56, .37, 1.00, .93), (-.24, .38, 1.11, 1.04))):
        rod(stage, rack + f"/Branch{i}", (-.40, .36, trunk_z), (cx, cy, surface-.012), .009, "metal", True)
        cylinder(stage, rack + f"/CupPad{i}", (cx, cy, surface-.005), .070, .010, "wood", True)
        tube(stage, rack + f"/CupRim{i}", [(cx+.069*math.cos(a*math.tau/48),
             cy+.069*math.sin(a*math.tau/48), surface+.003) for a in range(48)], .0025, "metal", True)
    cfg = CONFIG["objects"]["glass"]
    rigid(stage, cfg["prim_path"], cfg["initial_position"], cfg["mass"])
    cylinder(stage, cfg["prim_path"] + "/Bottom", (0, 0, -.067), .04, .006, "glass", True)
    for i in range(20):
        angle = 2 * math.pi * i / 20
        wall = UsdGeom.Cube.Define(stage, cfg["prim_path"] + f"/Wall{i}")
        wall.CreateSizeAttr(1)
        wall.AddTranslateOp().Set(Gf.Vec3d(.037 * math.cos(angle), .037 * math.sin(angle), 0))
        wall.AddRotateZOp().Set(math.degrees(angle))
        wall.AddScaleOp().Set(Gf.Vec3f(.006, .013, .134))
        finish_shape(stage, wall, "glass", True)
    xform(stage, cfg["prim_path"] + "/GraspHint", (0, 0, .025))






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
    glass_scene(stage)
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
