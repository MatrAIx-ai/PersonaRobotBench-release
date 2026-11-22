"""Build self-contained desk USD and composed G1 stages. Run in ordinary USD Python or Isaac Sim."""
from pathlib import Path
import math
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
from task_logic import ROOT, CONFIG, read_config

OUT = ROOT / "scenes"
COLORS = {"wood": (0.57, 0.36, 0.19), "metal": (0.12, 0.16, 0.20),
          "keyboard": (0.13, 0.16, 0.20), "key": (0.28, 0.32, 0.36),
          "mouse": (0.08, 0.50, 0.65), "notebook": (0.89, 0.38, 0.16),
          "paper": (0.95, 0.93, 0.87), "mug": (0.10, 0.64, 0.54),
          "coffee": (0.16, 0.07, 0.03), "screen": (0.10, 0.24, 0.36),
          "floor": (0.78, 0.80, 0.82)}

def xform(stage, path, pos=(0, 0, 0)):
    obj = UsdGeom.Xform.Define(stage, path)
    obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
    return obj

def material(stage, name, color, roughness=0.5):
    mat = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    shader = UsdShade.Shader.Define(stage, f"{mat.GetPath()}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat

def finish_shape(stage, shape, color, collision=False):
    shape.CreateDisplayColorAttr([Gf.Vec3f(*COLORS[color])])
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(UsdShade.Material(stage.GetPrimAtPath(f"/World/Looks/{color}")))
    if collision:
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        UsdShade.MaterialBindingAPI(shape.GetPrim()).Bind(
            UsdShade.Material(stage.GetPrimAtPath("/World/Looks/Contact")), materialPurpose="physics")
    return shape

def cube(stage, path, pos, size, color, collision=False, yaw=0):
    obj = UsdGeom.Cube.Define(stage, path)
    obj.CreateSizeAttr(1)
    obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if yaw:
        obj.AddRotateZOp().Set(yaw)
    obj.AddScaleOp().Set(Gf.Vec3f(*size))
    return finish_shape(stage, obj, color, collision)

def cylinder(stage, path, pos, radius, height, color, collision=False):
    obj = UsdGeom.Cylinder.Define(stage, path)
    obj.CreateRadiusAttr(radius)
    obj.CreateHeightAttr(height)
    obj.CreateAxisAttr("Z")
    obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
    return finish_shape(stage, obj, color, collision)

def camera(stage, path, eye, target):
    cam = UsdGeom.Camera.Define(stage, path)
    transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
    cam.AddTransformOp().Set(transform)
    cam.CreateFocalLengthAttr(35)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100))

def build_environment():
    OUT.mkdir(exist_ok=True)
    stage = Usd.Stage.CreateNew(str(OUT / "shared_desk.usda"))
    world = xform(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    stage.SetTimeCodesPerSecond(60)
    stage.GetRootLayer().customLayerData = {"task_id": CONFIG["task_id"], "instruction": CONFIG["instruction"],
        "note": "Identical initial scene for both personas. Persona information is supplied separately."}
    for key, color in COLORS.items():
        material(stage, key, color)
    contact = UsdShade.Material.Define(stage, "/World/Looks/Contact")
    physics_mat = UsdPhysics.MaterialAPI.Apply(contact.GetPrim())
    physics_mat.CreateStaticFrictionAttr(0.8)
    physics_mat.CreateDynamicFrictionAttr(0.65)
    physics_mat.CreateRestitutionAttr(0.0)
    phys = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    phys.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    phys.CreateGravityMagnitudeAttr(9.81)
    cube(stage, "/World/Floor", (0, 0, -0.025), (4, 4, 0.05), "floor", True)
    xform(stage, "/World/Desk")
    cube(stage, "/World/Desk/Top", (0, 0, 0.715), (1.2, 0.8, 0.05), "wood", True)
    for i, (x, y) in enumerate(((-0.52, -0.32), (0.52, -0.32), (-0.52, 0.32), (0.52, 0.32))):
        cube(stage, f"/World/Desk/Leg{i}", (x, y, 0.345), (0.05, 0.05, 0.69), "metal", True)
    for name in ("keyboard", "monitor"):
        cfg = CONFIG["objects"][name]
        xform(stage, cfg["prim_path"], cfg["initial_position"])
    kb = "/World/Desk/Keyboard"
    cube(stage, kb+"/Body", (0, 0, 0), (0.45, 0.16, 0.028), "keyboard", True)
    for row in range(5):
        for col in range(15):
            cube(stage, kb+f"/Key_{row}_{col}", (-0.203+col*0.029, -0.056+row*0.026, 0.016),
                 (0.023, 0.019, 0.004), "key")
    mon = "/World/Desk/Monitor"
    cube(stage, mon+"/Foot", (0, 0, -0.207), (0.20, 0.18, 0.016), "metal", True)
    cube(stage, mon+"/Stand", (0, 0, -0.126), (0.05, 0.035, 0.15), "metal", True)
    cube(stage, mon+"/Housing", (0, 0.02, 0.058), (0.44, 0.026, 0.31), "metal", True)
    cube(stage, mon+"/Screen", (0, 0.005, 0.058), (0.412, 0.003, 0.28), "screen")
    # Simple UI details modeled in the asset; no external textures.
    for i in range(4):
        cube(stage, mon+f"/UI_Line{i}", (-0.04, 0.0025, 0.12-i*0.035), (0.25-i*0.025, 0.001, 0.008), "mouse")
    xform(stage, "/World/Objects")
    for name in ("mouse", "notebook", "mug"):
        cfg = CONFIG["objects"][name]
        body = xform(stage, cfg["prim_path"], cfg["initial_position"])
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim()).CreateRigidBodyEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(cfg["mass"])
    mouse = "/World/Objects/Mouse"
    ellipsoid = UsdGeom.Sphere.Define(stage, mouse+"/Body")
    ellipsoid.CreateRadiusAttr(1)
    ellipsoid.AddScaleOp().Set(Gf.Vec3f(0.0325, 0.0525, 0.019))
    finish_shape(stage, ellipsoid, "mouse")
    proxy = cube(stage, mouse+"/CollisionProxy", (0, 0, 0), (0.065, 0.105, 0.038), "mouse", True)
    proxy.CreateVisibilityAttr("invisible")
    cube(stage, mouse+"/Wheel", (0, 0.016, 0.018), (0.009, 0.019, 0.003), "metal")
    notebook = "/World/Objects/Notebook"
    cube(stage, notebook+"/Body", (0, 0, 0), (0.18, 0.23, 0.018), "notebook", True)
    cube(stage, notebook+"/Pages", (0.003, 0, 0), (0.172, 0.224, 0.012), "paper")
    cube(stage, notebook+"/Cover", (0, 0, 0.008), (0.18, 0.23, 0.002), "notebook")
    cube(stage, notebook+"/Spine", (-0.081, 0, 0.0095), (0.012, 0.23, 0.001), "metal")
    mug = "/World/Objects/Mug"
    cylinder(stage, mug+"/Bottom", (0, 0, -0.052), 0.045, 0.006, "mug", True)
    # Compound box wall colliders preserve the opening; no convex hull over the whole mug.
    for i in range(32):
        a = 2*math.pi*i/32
        cube(stage, mug+f"/Wall{i}", (0.042*math.cos(a), 0.042*math.sin(a), 0.003),
             (0.006, 0.009, 0.104), "mug", True, math.degrees(a))
    cylinder(stage, mug+"/Coffee", (0, 0, 0.044), 0.038, 0.002, "coffee")
    for name, pos, size in (("HandleUpper", (0.062, 0, 0.031), (0.056, 0.014, 0.013)),
                            ("HandleLower", (0.062, 0, -0.026), (0.056, 0.014, 0.013)),
                            ("HandleOuter", (0.083, 0, 0.0025), (0.014, 0.014, 0.062))):
        cube(stage, mug+"/"+name, pos, size, "mug", True)
    # Frame hints only: not grasp constraints or extra fixtures.
    for name, p in (("Mouse", (0, 0, 0.016)), ("Notebook", (-0.085, 0, 0)), ("Mug", (0.083, 0, 0.0025))):
        xform(stage, f"/World/Objects/{name}/GraspHint", p)
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Ambient")
    dome.CreateIntensityAttr(650)
    light = UsdLux.RectLight.Define(stage, "/World/Lights/Key")
    light.CreateIntensityAttr(1800)
    light.CreateWidthAttr(2)
    light.CreateHeightAttr(2)
    light.AddTranslateOp().Set(Gf.Vec3d(0.3, -0.5, 2.7))
    camera(stage, "/World/Cameras/Overview", CONFIG["preview_camera"]["position"], CONFIG["preview_camera"]["target"])
    camera(stage, "/World/Cameras/TopDown", (0, 0, 2.7), (0, 0, 0.74-0.001))
    # Top-down lookAt needs a nonparallel up vector.
    top = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Cameras/TopDown"))
    top.GetOrderedXformOps()[0].Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(0, 0, 2.7), Gf.Vec3d(0, 0, 0.74), Gf.Vec3d(0, 1, 0)).GetInverse())
    stage.GetRootLayer().Save()
    return stage

def compose_robot(environment, robot_asset=None):
    stage = Usd.Stage.CreateNew(str(OUT / "shared_desk_g1.usda"))
    stage.GetRootLayer().subLayerPaths = ["shared_desk.usda"]
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    robot = UsdGeom.Xform.Define(stage, "/World/Robot")
    asset = robot_asset or read_config("robot.json")["public_asset_url"]
    # Author the desired variants before referencing the vendor default (which enables sensors).
    for name, selection in (("left_hand", "ThreeFinger"), ("right_hand", "ThreeFinger"),
                             ("Physics", "PhysX"), ("Sensor", "None"), ("Thor", "None")):
        robot.GetPrim().GetVariantSets().AddVariantSet(name).SetVariantSelection(selection)
    robot.GetPrim().GetReferences().AddReference(asset)
    m = CONFIG["robot_mount"]
    q = m["orientation_wxyz"]
    transform = Gf.Matrix4d().SetRotate(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
    transform.SetTranslateOnly(Gf.Vec3d(*m["position"]))
    robot.MakeMatrixXform().Set(transform)
    # Pin pelvis to world for manipulation; never pin every link.
    joint = UsdPhysics.FixedJoint.Define(stage, "/World/Robot/TaskBaseAnchor")
    joint.CreateBody1Rel().SetTargets(["/World/Robot/pelvis"])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*m["position"]))
    joint.CreateLocalRot0Attr(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    joint.CreateLocalRot1Attr(Gf.Quatf(1))
    for p in Usd.PrimRange(robot.GetPrim()):
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            p.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    UsdPhysics.ArticulationRootAPI.Apply(joint.GetPrim())
    stage.GetRootLayer().Save()
    return stage

def goal_layers():
    for persona, targets in read_config("reference_goals.json").items():
        if persona not in ("A", "B"):
            continue
        stage = Usd.Stage.CreateNew(str(OUT / f"goal_{persona}.usda"))
        stage.GetRootLayer().subLayerPaths = ["shared_desk_g1.usda"]
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        stage.GetRootLayer().customLayerData = {"preview_only": True, "persona": persona}
        for name, pos in targets.items():
            stage.OverridePrim(CONFIG["objects"][name]["prim_path"]).GetAttribute("xformOp:translate").Set(Gf.Vec3d(*pos))
        stage.GetRootLayer().Save()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-asset", help="Optional local G1 USD path; relative paths are resolved from scenes/")
    args = parser.parse_args()
    env = build_environment()
    compose_robot(env, args.robot_asset)
    goal_layers()
    print(f"Wrote environment, G1 composition and both goal previews in {OUT}")
