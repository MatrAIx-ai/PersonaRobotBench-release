"""Build portable coffee, shoe, and articulated-garment USD task environments."""
import math
from pathlib import Path
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
from task_logic import ROOT, CONFIG, read_config

OUT = ROOT / "scenes"
PALETTE = {"wood": (0.62, 0.43, 0.27), "white": (0.9, 0.9, 0.86), "metal": (0.18, 0.22, 0.25),
           "black": (0.055, 0.065, 0.075), "teal": (0.10, 0.58, 0.56), "blue": (0.14, 0.34, 0.72),
           "orange": (0.85, 0.38, 0.12), "brown": (0.25, 0.11, 0.045), "silver": (0.65, 0.70, 0.73),
           "floor": (0.72, 0.76, 0.79), "glass": (0.68, 0.81, 0.86)}

def xform(stage, path, pos=(0, 0, 0), orientation=(1, 0, 0, 0)):
    obj = UsdGeom.Xform.Define(stage, path)
    obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
    obj.AddOrientOp().Set(Gf.Quatf(orientation[0], Gf.Vec3f(*orientation[1:])))
    return obj

def finish_shape(stage, shape, color, collision=False):
    prim = shape.GetPrim()
    shape.CreateDisplayColorAttr([Gf.Vec3f(*PALETTE[color])])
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

def sphere(stage, path, pos, size, color, collision=False):
    obj = UsdGeom.Sphere.Define(stage, path)
    obj.CreateRadiusAttr(1)
    obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
    obj.AddScaleOp().Set(Gf.Vec3f(*(v/2 for v in size)))
    return finish_shape(stage, obj, color, collision)

def rigid(stage, path, position, mass, orientation=(1, 0, 0, 0)):
    body = xform(stage, path, position, orientation)
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim()).CreateRigidBodyEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(mass)
    body.GetPrim().AddAppliedSchema("PhysxRigidBodyAPI")
    body.GetPrim().CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
    body.GetPrim().CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(16)
    return body

def table(stage, path, center, width, depth, surface):
    xform(stage, path, center)
    cube(stage, path+"/Top", (0, 0, surface-0.025), (width, depth, 0.05), "wood", True)
    for i, (x, y) in enumerate(((-width/2+.07, -depth/2+.07), (width/2-.07, -depth/2+.07), (-width/2+.07, depth/2-.07), (width/2-.07, depth/2-.07))):
        cube(stage, path+f"/Leg{i}", (x, y, (surface-.05)/2), (.055, .055, surface-.05), "metal", True)

def coffee(stage):
    # A 0.62 m deep counter (y -0.40..0.22); the machine stands 0.32 m behind its front edge,
    # so the G1 at the counter reaches the cups beside it.
    front, depth = -.40, .62
    center = (0, front + depth/2, 0)
    table(stage, "/World/Station", center, 1.4, depth, .78)
    cfg = CONFIG["objects"]["machine"]
    machine = cfg["prim_path"]
    xform(stage, machine, [p - c for p, c in zip(cfg["initial_position"], center)])
    cube(stage, machine+"/Housing", (0,.04,.015), (.28,.22,.33), "black", True)
    cube(stage, machine+"/WaterTank", (.10,.08,.045), (.065,.16,.24), "glass")
    cube(stage, machine+"/ControlFace", (0,-.072,.08), (.25,.01,.17), "metal", True)
    for i in range(3):
        cylinder(stage, machine+f"/Button{i}", (-.065+i*.065,-.081,.09), .015,.012,"silver",axis="Y")
    cube(stage, machine+"/Display", (.02,-.083,.14), (.075,.005,.027), "teal")
    cube(stage, machine+"/DripTray", (0,-.07,-.165), (.28,.14,.03), "silver", True)
    cylinder(stage, machine+"/Spout", (0,-.11,-.05), .016,.07,"silver",True)
    for name in ("mug", "sugar", "spoon"):
        cfg = CONFIG["objects"][name]
        rigid(stage, cfg["prim_path"], cfg["initial_position"], cfg["mass"])
    mug = CONFIG["objects"]["mug"]["prim_path"]
    cylinder(stage, mug+"/Bottom", (0,0,-.052), .045,.006,"teal",True)
    for i in range(24):
        a = 2*math.pi*i/24
        cube(stage, mug+f"/Wall{i}", (.042*math.cos(a),.042*math.sin(a),.003),(.006,.012,.104),"teal",True,math.degrees(a))
    for key, pos, size in (("Upper",(.062,0,.031),(.056,.014,.013)), ("Lower",(.062,0,-.026),(.056,.014,.013)), ("Outer",(.083,0,.0025),(.014,.014,.062))):
        cube(stage, mug+"/Handle"+key,pos,size,"teal",True)
    sugar = CONFIG["objects"]["sugar"]["prim_path"]
    cylinder(stage, sugar+"/Jar", (0,0,-.005), .05,.12,"white",True)
    cylinder(stage, sugar+"/Lid", (0,0,.057), .05,.016,"wood",True)
    cylinder(stage, sugar+"/Knob", (0,0,.064), .012,.002,"metal")
    spoon = CONFIG["objects"]["spoon"]["prim_path"]
    cube(stage, spoon+"/Handle", (0,-.025,0), (.012,.14,.005),"silver",True)
    sphere(stage, spoon+"/Bowl", (0,.065,0), (.035,.06,.007),"silver")
    cube(stage, spoon+"/BowlCollider", (0,.065,0), (.035,.06,.007),"silver",True).CreateVisibilityAttr("invisible")
    for name in ("mug", "sugar", "spoon"):
        xform(stage, CONFIG["objects"][name]["prim_path"]+"/GraspHint")

def shoes(stage):
    # Open-top stepped two-tier shoe rack on +X beside the +Y staging bench on -X.
    # Both sit facing the open -Y workspace so the G1 approaches without turning 180 deg,
    # the upper shelf is unobstructed from above, and the lower shelf sits fully forward
    # of the upper shelf for unobstructed vertical placement without lifting into the collar.
    xform(stage, "/World/Rack", (0.34, 0, 0))
    cube(stage, "/World/Rack/Lower", (0, 0.505, 0.40), (1.13, 0.31, 0.04), "wood", True)
    cube(stage, "/World/Rack/Upper", (0, 0.803, 0.93), (1.13, 0.31, 0.04), "wood", True)
    for i, x in enumerate((-0.545, 0.545)):
        cube(stage, f"/World/Rack/LowerSide{i}", (x, 0.505, 0.19), (0.04, 0.31, 0.38), "white", True)
        cube(stage, f"/World/Rack/Side{i}", (x, 0.803, 0.455), (0.04, 0.31, 0.91), "white", True)
    cube(stage, "/World/Rack/Back", (0, 0.9755, 0.475), (1.13, 0.035, 0.95), "white", True)
    table(stage, "/World/StagingBench", (-1.26, 0.68, 0), 1.40, 0.36, 0.50)
    for name,cfg in CONFIG["objects"].items():
        if not cfg["movable"]:
            continue
        path = cfg["prim_path"]
        rigid(stage,path,cfg["initial_position"],cfg["mass"])
        color = "blue" if cfg["usage"] == "frequent" else "brown"
        cube(stage,path+"/Sole",(0,0,-.05),(.12,.26,.02),"white" if color=="blue" else "black",True)
        cube(stage,path+"/Toe",(0,.045,-.013),(.116,.16,.055),color,True)
        cube(stage,path+"/Heel",(0,-.075,-.005),(.11,.10,.09),color,True)
        cube(stage,path+"/CollarFront",(0,-.033,.031),(.11,.016,.058),color,True)
        cube(stage,path+"/CollarBack",(0,-.116,.031),(.11,.016,.058),color,True)
        for i,x in enumerate((-.047,.047)):
            cube(stage,path+f"/CollarSide{i}",(x,-.075,.031),(.016,.075,.058),color,True)
        for i in range(4):
            cube(stage,path+f"/Lace{i}",(0,-.022+i*.024,.017),(.075,.006,.004),"white")
        xform(stage,path+"/GraspHint",(0,-.07,.055))

def garment(stage, name, cfg):
    path = cfg["placement_path"]
    xform(stage,path,cfg["initial_position"])
    base = rigid(stage,cfg["prim_path"],(0,0,0),cfg["mass"]*.6)
    UsdPhysics.ArticulationRootAPI.Apply(base.GetPrim())
    base.GetPrim().AddAppliedSchema("PhysxContactReportAPI")
    base.GetPrim().CreateAttribute("physxContactReport:threshold",Sdf.ValueTypeNames.Float).Set(0.0)
    if name == "shirt":
        cube(stage,cfg["prim_path"]+"/Body",(0,-.045,0),(.20,.19,.012),"orange",True)
        for side in (-1,1):
            cube(stage,cfg["prim_path"]+f"/Shoulder{side+1}",(side*.069,.12,0),(.062,.04,.012),"orange",True)
        for side in (-1,1):
            cube(stage,cfg["prim_path"]+f"/CollarBridge{side+1}",(side*.096,.08,0),(.008,.06,.012),"orange",True)
        cube(stage,cfg["prim_path"]+"/Placket",(0,-.02,.0065),(.014,.18,.001),"white")
    else:
        cube(stage,cfg["prim_path"]+"/Waist",(0,0,0),(.28,.20,.012),"blue",True)
        cube(stage,cfg["prim_path"]+"/Belt",(0,.085,.007),(.28,.015,.002),"black")
    for key, joint_cfg in cfg["fold_joints"].items():
        link = rigid(stage,joint_cfg["link_path"],joint_cfg["hinge"],cfg["mass"]*.4/len(cfg["fold_joints"]))
        if name == "shirt":
            sign = joint_cfg["side_sign"]
            cube(stage,joint_cfg["link_path"]+"/Panel",(sign*.055,-.01,-joint_cfg["hinge"][2]),(.11,.26,.006),"orange",True)
        else:
            for i,x in enumerate((-.075,.075)):
                cube(stage,joint_cfg["link_path"]+f"/Leg{i}",(x,-.10,-joint_cfg["hinge"][2]),(.13,.20,.006),"blue",True)
        joint = UsdPhysics.RevoluteJoint.Define(stage,path+"/Joints/"+key)
        joint.CreateBody0Rel().SetTargets([base.GetPath()])
        joint.CreateBody1Rel().SetTargets([link.GetPath()])
        joint.CreateAxisAttr(joint_cfg["axis"])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*joint_cfg["hinge"]))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0,0,0))
        joint.CreateLocalRot0Attr(Gf.Quatf(1))
        joint.CreateLocalRot1Attr(Gf.Quatf(1))
        joint.CreateLowerLimitAttr(joint_cfg["limits_deg"][0])
        joint.CreateUpperLimitAttr(joint_cfg["limits_deg"][1])
        # Passive hinge friction models resistance to folding; no motor drives.
        joint.GetPrim().AddAppliedSchema("PhysxJointAPI")
        joint.GetPrim().CreateAttribute("physxJoint:jointFriction",Sdf.ValueTypeNames.Float).Set(1.0)
        # Robot contacts must perform folding.
        link.GetPrim().AddAppliedSchema("PhysxContactReportAPI")
        link.GetPrim().CreateAttribute("physxContactReport:threshold",Sdf.ValueTypeNames.Float).Set(0.0)

def laundry(stage):
    xform(stage,"/World/Closet")
    for i,x in enumerate((-.60,0,.60)):
        cube(stage,f"/World/Closet/Side{i}",(x,.38,.83),(.035,.52,1.66),"white",True)
    cube(stage,"/World/Closet/Back",(0,.655,.83),(1.24,.035,1.66),"white",True)
    cube(stage,"/World/Closet/Top",(0,.38,1.66),(1.24,.57,.035),"wood",True)
    cube(stage,"/World/Closet/LowerShelf",(-.30,.38,.36),(.56,.50,.04),"wood",True)
    cube(stage,"/World/Closet/RightShelf",(.30,.38,.95),(.56,.50,.04),"wood",True)
    xform(stage,"/World/Closet/Drawer",(.285,-.03,0))
    cube(stage,"/World/Closet/Drawer/Bottom",(0,0,.555),(.48,.42,.03),"wood",True)
    for i,x in enumerate((-.25,.25)):
        cube(stage,f"/World/Closet/Drawer/Side{i}",(x,0,.61),(.02,.44,.11),"wood",True)
    for key,y in (("Front",-.22),("Back",.22)):
        cube(stage,"/World/Closet/Drawer/"+key,(0,y,.61),(.52,.02,.11),"wood",True)
    cube(stage,"/World/Closet/Drawer/Handle",(0,-.245,.61),(.12,.025,.025),"metal")
    cylinder(stage,"/World/Closet/Rail",(-.30,.24,1.51),.013,.52,"silver",True,"X")
    # Fixed hanger with shoulder ledges and shallow front/back retention lips.
    # The rigid collar rests on these ledges through contact, without an attachment joint.
    hanger = xform(stage,"/World/Closet/Hanger",(-.285,.24,1.33))
    UsdPhysics.RigidBodyAPI.Apply(hanger.GetPrim()).CreateKinematicEnabledAttr(True)
    cylinder(stage,"/World/Closet/Hanger/Stem",(0,0,.095),.008,.16,"silver",True)
    cube(stage,"/World/Closet/Hanger/HookTop",(.015,0,.18),(.045,.018,.014),"silver",True)
    cube(stage,"/World/Closet/Hanger/HookSide",(.034,0,.16),(.014,.018,.05),"silver",True)
    for i,side in enumerate((-1,1)):
        cube(stage,f"/World/Closet/Hanger/Arm{i}",(side*.065,0,-.03),(.045,.028,.025),"wood",True)
        for j,y in enumerate((-.018,.018)):
            cube(stage,f"/World/Closet/Hanger/Retainer{i}_{j}",(side*.065,y,-.015),(.045,.008,.055),"wood",True)
    cube(stage,"/World/Closet/Hanger/Bottom",(0,.045,-.065),(.27,.018,.018),"wood",True)
    table(stage,"/World/StagingTable",(0,-.51,0),1.22,.42,.74)
    for name,cfg in CONFIG["objects"].items():
        if cfg.get("fold_joints"):
            garment(stage,name,cfg)

def camera(stage,path,eye,target,up=(0,0,1)):
    cam = UsdGeom.Camera.Define(stage,path)
    cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(*up)).GetInverse())
    cam.CreateFocalLengthAttr(35)
    cam.CreateClippingRangeAttr(Gf.Vec2f(.01,100))

def build_environment():
    OUT.mkdir(exist_ok=True)
    stage = Usd.Stage.CreateNew(str(OUT/(CONFIG["scene_name"]+".usda")))
    world = xform(stage,"/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage,"Z")
    UsdGeom.SetStageMetersPerUnit(stage,1)
    stage.SetTimeCodesPerSecond(120)
    stage.GetRootLayer().customLayerData = {"task_id": CONFIG["task_id"], "instruction": CONFIG["instruction"],
        "initial_state": "Identical for both personas; preferences supplied by the task adapter."}
    xform(stage,"/World/Looks")
    for name,color in PALETTE.items():
        mat = UsdShade.Material.Define(stage,"/World/Looks/"+name)
        shader = UsdShade.Shader.Define(stage,str(mat.GetPath())+"/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(.4)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),"surface")
    mat = UsdShade.Material.Define(stage,"/World/Looks/Contact")
    physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    physics.CreateStaticFrictionAttr(.8)
    physics.CreateDynamicFrictionAttr(.65)
    physics.CreateRestitutionAttr(0)
    scene = UsdPhysics.Scene.Define(stage,"/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1))
    scene.CreateGravityMagnitudeAttr(9.81)
    scene.GetPrim().AddAppliedSchema("PhysxSceneAPI")
    scene.GetPrim().CreateAttribute("physxScene:enableCCD",Sdf.ValueTypeNames.Bool).Set(True)
    scene.GetPrim().CreateAttribute("physxScene:enableGPUDynamics",Sdf.ValueTypeNames.Bool).Set(False)
    cube(stage,"/World/Floor",(0,0,-.025),(4,4,.05),"floor",True)
    xform(stage,"/World/Objects")
    {"coffee":coffee,"shoes":shoes,"laundry":laundry}[CONFIG["task_type"]](stage)
    dome = UsdLux.DomeLight.Define(stage,"/World/Lights/Ambient")
    dome.CreateIntensityAttr(650)
    light = UsdLux.RectLight.Define(stage,"/World/Lights/Key")
    light.CreateIntensityAttr(1800)
    light.CreateWidthAttr(2)
    light.CreateHeightAttr(2)
    light.AddTranslateOp().Set(Gf.Vec3d(.3,-.5,2.7))
    cfg = CONFIG["preview_camera"]
    camera(stage,"/World/Cameras/Overview",cfg["position"],cfg["target"])
    camera(stage,"/World/Cameras/TopDown",(0,0,3.2),(0,0,.6),(0,1,0))
    stage.GetRootLayer().Save()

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

def build():
    build_environment()
    compose_robot()
    for persona in ("A","B"):
        stage = Usd.Stage.CreateNew(str(OUT/("goal_"+persona+".usda")))
        stage.GetRootLayer().subLayerPaths = [CONFIG["scene_name"]+"_g1.usda"]
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        UsdGeom.SetStageUpAxis(stage,"Z")
        UsdGeom.SetStageMetersPerUnit(stage,1)
        stage.GetRootLayer().customLayerData = {"preview_only":True,"persona":persona,
            "note":"Directly authored example arrangement; not an executed robot policy."}
        apply_reference(stage,persona)
        stage.GetRootLayer().Save()
    print("Built",CONFIG["title"],"in",OUT)

if __name__ == "__main__":
    build()
