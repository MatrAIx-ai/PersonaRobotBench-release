"""Build portable persona USD task environments, including the medical suite (tasks 13-16)."""
import math
from pathlib import Path
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
ROOT = None
CONFIG = None
OUT = None
read_config = None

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


def mug_shape(stage,path,color='teal'):
    cylinder(stage,path+'/Bottom',(0,0,-.052),.045,.006,color,True)
    for i in range(24):
        a=2*math.pi*i/24
        cube(stage,path+f'/Wall{i}',(.042*math.cos(a),.042*math.sin(a),.003),(.006,.012,.104),color,True,math.degrees(a))
    for key,pos,size in (('Upper',(.062,0,.031),(.056,.014,.013)),('Lower',(.062,0,-.026),(.056,.014,.013)),('Outer',(.083,0,.0025),(.014,.014,.062))):
        cube(stage,path+'/Handle'+key,pos,size,color,True)


def drink_shape(stage,path):
    cylinder(stage,path+'/Body',(0,0,0),.048,.12,'glass',True)
    cylinder(stage,path+'/Rim',(0,0,.056),.049,.008,'silver')
    cylinder(stage,path+'/Liquid',(0,0,.035),.043,.004,'brown')


def movable(stage,name,cfg):
    path=cfg['prim_path']
    rigid(stage,path,cfg['initial_position'],cfg['mass'])
    shape=cfg['shape']
    if shape=='mug':mug_shape(stage,path)
    elif shape=='glass_cup':drink_shape(stage,path)
    elif shape=='chopsticks':
        for i,x in enumerate((-.018,.018)):
            cylinder(stage,path+f'/Stick{i}',(x,0,0),.005,.20,'brown',True,'Y')
    elif shape=='spoon':
        cube(stage,path+'/Handle',(0,-.035,0),(.009,.14,.007),'silver',True)
        sphere(stage,path+'/Bowl',(0,.055,0),(.048,.055,.008),'silver')
        cube(stage,path+'/BowlCollider',(0,.055,0),(.048,.055,.008),'silver',True).CreateVisibilityAttr('invisible')
    elif shape=='fork':
        cube(stage,path+'/Handle',(0,-.03,0),(.014,.13,.007),'silver',True)
        cube(stage,path+'/Head',(0,.055,0),(.049,.045,.007),'silver',True)
        for i,x in enumerate((-.018,-.006,.006,.018)):
            cube(stage,path+f'/Tine{i}',(x,.09,0),(.006,.04,.007),'silver',True)
    elif shape=='knife':
        cube(stage,path+'/Grip',(0,-.047,0),(.023,.095,.009),'black',True)
        cube(stage,path+'/Blade',(0,.05,0),(.022,.105,.006),'silver',True)
    elif shape=='phone':
        cube(stage,path+'/Body',(0,0,0),(.085,.145,.014),'black',True)
        cube(stage,path+'/Screen',(0,0,.0075),(.076,.128,.001),'blue')
    elif shape=='water':drink_shape(stage,path)
    elif shape=='glasses':
        for i,x in enumerate((-.036,.036)):
            cylinder(stage,path+f'/Lens{i}',(x,0,0),.027,.006,'black',True)
            cylinder(stage,path+f'/LensGlass{i}',(x,0,.004),.021,.002,'glass')
        cube(stage,path+'/Bridge',(0,0,.004),(.025,.007,.005),'black',True)
        for i,x in enumerate((-.06,.06)):
            cube(stage,path+f'/Temple{i}',(x,-.018,0),(.007,.052,.006),'black',True)
    elif shape=='remote':
        cube(stage,path+'/Body',(0,0,0),(.16,.07,.034),'black',True)
        for i in range(4):
            cylinder(stage,path+f'/Button{i}',(-.05+i*.032,0,.018),.008,.003,'blue')
    elif shape=='folded_blanket':
        for i in range(3):
            cube(stage,path+f'/Layer{i}',(0,0,-.025+i*.026),(.32,.22,.026),'blue',True)
        cube(stage,path+'/Fold',(0,.09,.016),(.32,.02,.008),'teal')
    elif shape in MEDICAL_SHAPES:MEDICAL_SHAPES[shape](stage,path,cfg)
    else:raise ValueError(shape)
    xform(stage,path+'/GraspHint')


def dining(stage):
    table(stage,'/World/DiningTable',(0,.10,0),1.62,1.0,.78)
    cylinder(stage,'/World/DiningTable/Plate',(0,.21,.792),.145,.024,'white',True)
    cylinder(stage,'/World/DiningTable/PlateInner',(0,.21,.807),.105,.003,'metal')
    for i,x in enumerate((-.55,-.35,.25,.40,.58)):
        cube(stage,f'/World/DiningTable/PlaceMarker{i}',(x,-.25,.781),(.11,.22,.002),'wood')
    for name,cfg in CONFIG['objects'].items():movable(stage,name,cfg)


def bedside(stage):
    table(stage,'/World/BedsideTable',(.12,0,0),1.0,.66,.72)
    xform(stage,'/World/Bed',(-1.03,.06,0))
    cube(stage,'/World/Bed/Frame',(0,0,.29),(1.13,1.25,.25),'wood',True)
    cube(stage,'/World/Bed/Mattress',(0,0,.48),(1.08,1.18,.14),'white',True)
    cube(stage,'/World/Bed/Pillow',(0,.38,.57),(.65,.28,.07),'blue')
    cube(stage,'/World/BedsideTable/LampBase',(0,.24,.735),(.10,.10,.025),'metal',True)
    cylinder(stage,'/World/BedsideTable/LampStem',(0,.24,.86),.012,.23,'silver')
    cylinder(stage,'/World/BedsideTable/LampShade',(0,.24,1.0),.10,.10,'white')
    xform(stage,'/World/BedsideTable/GlassesCase',(.30,.18,0))
    cube(stage,'/World/BedsideTable/GlassesCase/Base',(0,0,.723),(.21,.13,.006),'black',True)
    for i,x in enumerate((-.105,.105)):
        cube(stage,f'/World/BedsideTable/GlassesCase/Side{i}',(x,0,.736),(.008,.13,.026),'black',True)
    for i,y in enumerate((-.065,.065)):
        cube(stage,f'/World/BedsideTable/GlassesCase/End{i}',(0,y,.736),(.21,.008,.026),'black',True)
    for name,cfg in CONFIG['objects'].items():movable(stage,name,cfg)


def handover(stage):
    table(stage,'/World/HandoverTable',(0,-.15,0),1.25,.52,.74)
    xform(stage,'/World/Receiver')
    cube(stage,'/World/Receiver/Torso',(0,.86,1.08),(.43,.16,.7),'blue')
    sphere(stage,'/World/Receiver/Head',(0,.86,1.58),(.24,.22,.28),'white')
    for side,x in (('Left',-.43),('Right',.43)):
        cube(stage,f'/World/Receiver/{side}Forearm',(x,.58,.82),(.11,.52,.11),'white',True)
        cube(stage,f'/World/Receiver/{side}Palm',(x,.34,.895),(.27,.22,.05),'white',True)
        cube(stage,f'/World/Receiver/{side}Marker',(x,.34,.922),(.13,.13,.003),'teal' if side=='Left' else 'orange')
    for name,cfg in CONFIG['objects'].items():movable(stage,name,cfg)


def living(stage):
    xform(stage,'/World/Sofa')
    cube(stage,'/World/Sofa/Seat',(0,.55,.36),(1.24,.78,.32),'blue',True)
    cube(stage,'/World/Sofa/SeatCushion',(0,.55,.505),(1.22,.74,.03),'teal',True)
    cube(stage,'/World/Sofa/Back',(0,.91,.78),(1.58,.14,.76),'blue',True)
    for side,x in (('Left',-.78),('Right',.78)):
        cube(stage,f'/World/Sofa/{side}Arm',(x,.55,.45),(.36,.82,.48),'blue',True)
        cube(stage,f'/World/Sofa/{side}ArmTop',(x,.55,.68),(.36,.82,.02),'teal',True)
    table(stage,'/World/CoffeeTable',(0,-.28,0),.90,.55,.42)
    table(stage,'/World/SideTable',(1.16,.04,0),.42,.42,.56)
    cube(stage,'/World/Rug',(.25,.0,.004),(2.9,2.0,.008),'white')
    for name,cfg in CONFIG['objects'].items():movable(stage,name,cfg)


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
    for name,color in (COLORS if CONFIG["task_type"] in MEDICAL_SCENES else PALETTE).items():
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
    {"dining":dining,"bedside":bedside,"handover":handover,"living":living,**MEDICAL_SCENES}[CONFIG["task_type"]](stage)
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

def configure(root):
    global ROOT, OUT, CONFIG, read_config
    ROOT = Path(root)
    OUT = ROOT / "scenes"
    read_config = lambda name: __import__("json").loads((ROOT / "config" / name).read_text())
    CONFIG = read_config("task.json")

def build(root):
    configure(root)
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




# ---------------------------------------------------------------------------
# Medical suite (tasks 13-16): overbed table, medication preparation, Mayo stand
# and blood-draw tube setup.  Furniture that defines a success region is built
# from config/task.json "layout", the same numbers task_logic uses for scoring.
# Earlier tasks never reach this section, so their USD output is unchanged.

MEDICAL_PALETTE = {"red": (0.80, 0.09, 0.08), "green": (0.10, 0.52, 0.24), "yellow": (0.93, 0.78, 0.12),
                   "amber": (0.62, 0.33, 0.07), "lightblue": (0.47, 0.72, 0.93), "gold": (0.86, 0.66, 0.16),
                   "lavender": (0.60, 0.44, 0.80), "gray": (0.52, 0.54, 0.57), "clear": (0.87, 0.89, 0.91),
                   "drape": (0.16, 0.40, 0.58), "scrubs": (0.20, 0.45, 0.38), "gown": (0.36, 0.56, 0.76),
                   "mint": (0.66, 0.81, 0.75), "cream": (0.94, 0.88, 0.68), "charcoal": (0.16, 0.17, 0.19),
                   "steel": (0.80, 0.82, 0.84)}
assert not set(MEDICAL_PALETTE) & set(PALETTE), "medical colours must not redefine household colours"
COLORS = {**PALETTE, **MEDICAL_PALETTE}


def slab(stage, path, x, y, z, color, collision=False):
    """Axis-aligned box given by its [min, max] ranges on each axis."""
    return cube(stage, path, ((x[0]+x[1])/2, (y[0]+y[1])/2, (z[0]+z[1])/2), (x[1]-x[0], y[1]-y[0], z[1]-z[0]), color, collision)


def ring(stage, path, center, radius, width, thickness, color, collision=True, segments=10):
    """Flat ring (finger loop) made of short tangential segments."""
    for i in range(segments):
        a = 2*math.pi*i/segments
        cube(stage, path+str(i), (center[0]+radius*math.cos(a), center[1]+radius*math.sin(a), 0),
             (width, 2*math.pi*radius/segments*1.15, thickness), color, collision, math.degrees(a))


def rimmed_tray(stage, path, region, floor_color, rim_color):
    """Tray whose inner floor is region inner_x/inner_y at height floor_z, with a raised rim."""
    (x0, x1), (y0, y1) = region["inner_x"], region["inner_y"]
    w, fz, rim, base = region["wall"], region["floor_z"], region["rim_height"], region["base_thickness"]
    xform(stage, path)
    slab(stage, path+"/Plate", (x0-w, x1+w), (y0-w, y1+w), (fz-base, fz), floor_color, True)
    z = (fz, fz+rim)
    slab(stage, path+"/RimFront", (x0-w, x1+w), (y0-w, y0), z, rim_color, True)
    slab(stage, path+"/RimBack", (x0-w, x1+w), (y1, y1+w), z, rim_color, True)
    slab(stage, path+"/RimLeft", (x0-w, x0), (y0, y1), z, rim_color, True)
    slab(stage, path+"/RimRight", (x1, x1+w), (y0, y1), z, rim_color, True)


def tube_rack(stage, path, rack, color, slot_marks=False):
    """Block rack with square wells centred on rack wells_x at rack center_y."""
    wells, cy, h = rack["wells_x"], rack["center_y"], rack["inner"]/2
    fz, top, edge = rack["floor_z"], rack["floor_z"]+rack["wall_height"], rack["edge"]
    x0, x1, y0, y1 = wells[0]-h-edge, wells[-1]+h+edge, cy-h-edge, cy+h+edge
    xform(stage, path)
    slab(stage, path+"/Base", (x0, x1), (y0, y1), (fz-rack["base_thickness"], fz), color, True)
    slab(stage, path+"/Front", (x0, x1), (y0, cy-h), (fz, top), color, True)
    slab(stage, path+"/Back", (x0, x1), (cy+h, y1), (fz, top), color, True)
    slab(stage, path+"/EndLeft", (x0, wells[0]-h), (cy-h, cy+h), (fz, top), color, True)
    slab(stage, path+"/EndRight", (wells[-1]+h, x1), (cy-h, cy+h), (fz, top), color, True)
    for i in range(len(wells)-1):
        slab(stage, path+f"/Divider{i}", (wells[i]+h, wells[i+1]-h), (cy-h, cy+h), (fz, top), color, True)
    if slot_marks:  # one to four dots on the front face identify draw slots 1-4
        for i, x in enumerate(wells):
            for j in range(i+1):
                cube(stage, path+f"/Slot{i+1}Mark{j}", (x+(j-i/2)*.006, y0-.0006, top-.012), (.004, .0012, .004), "charcoal")


def seated_patient(stage, path, x, y, arm_board=None):
    """Static visual mannequin seated in a recliner at midline x, facing -Y; y is the seat front.

    Prim names use the figure's anatomical sides: facing -Y, its left hand side is +X.
    arm_board ("left"/"right") extends that arm forward on a padded board.
    """
    xform(stage, path)
    c, p = path+"/Chair", path+"/Patient"
    xform(stage, c)
    xform(stage, p)
    slab(stage, c+"/Seat", (x-.31, x+.31), (y, y+.52), (.36, .48), "teal")
    slab(stage, c+"/Base", (x-.28, x+.28), (y+.04, y+.50), (.04, .36), "metal")
    slab(stage, c+"/Back", (x-.31, x+.31), (y+.52, y+.64), (.36, 1.22), "teal")
    sides = (("Left", 1), ("Right", -1))
    span = lambda s, a, b: (x+a, x+b) if s > 0 else (x-b, x-a)
    for side, s in sides:
        slab(stage, c+f"/{side}Arm", span(s, .31, .39), (y+.02, y+.60), (.36, .64), "teal")
    slab(stage, p+"/Thighs", (x-.19, x+.19), (y-.10, y+.42), (.48, .62), "gown")
    for side, s in sides:
        slab(stage, p+f"/{side}Shin", span(s, .05, .17), (y-.14, y-.02), (.06, .48), "gown")
        slab(stage, p+f"/{side}Foot", span(s, .05, .17), (y-.24, y-.02), (0, .07), "white")
    slab(stage, p+"/Torso", (x-.20, x+.20), (y+.30, y+.51), (.48, 1.08), "gown")
    cylinder(stage, p+"/Neck", (x, y+.405, 1.12), .05, .08, "white")
    sphere(stage, p+"/Head", (x, y+.40, 1.27), (.19, .21, .25), "white")
    for side, s in sides:
        xs = span(s, .20, .29)
        slab(stage, p+f"/{side}UpperArm", xs, (y+.34, y+.46), (.72, 1.06), "gown")
        if arm_board == side.lower():
            slab(stage, c+f"/{side}ArmBoard", (xs[0]-.02, xs[1]+.02), (y-.30, y+.10), (.58, .64), "charcoal")
            slab(stage, p+f"/{side}Forearm", xs, (y-.26, y+.46), (.64, .72), "white")
            sphere(stage, p+f"/{side}Hand", ((xs[0]+xs[1])/2, y-.29, .675), (.08, .10, .05), "white")
        else:
            slab(stage, p+f"/{side}Forearm", xs, (y, y+.46), (.64, .73), "white")
            sphere(stage, p+f"/{side}Hand", ((xs[0]+xs[1])/2, y-.03, .685), (.08, .10, .05), "white")


def standing_clinician(stage, path, x, y):
    """Static visual surgeon in scrubs at (x, y), facing -Y (left hand side = +X), gloved hands above the waist."""
    xform(stage, path)
    for side, s in (("Left", 1), ("Right", -1)):
        xs = (x+.03, x+.16) if s > 0 else (x-.16, x-.03)
        slab(stage, path+f"/{side}Leg", xs, (y-.07, y+.07), (.05, .86), "scrubs")
        slab(stage, path+f"/{side}ShoeCover", xs, (y-.12, y+.07), (0, .05), "lightblue")
        ua = (x+.22, x+.30) if s > 0 else (x-.30, x-.22)
        slab(stage, path+f"/{side}UpperArm", ua, (y-.06, y+.06), (1.12, 1.46), "scrubs")
        slab(stage, path+f"/{side}Forearm", ua, (y-.40, y-.04), (1.08, 1.16), "scrubs")
        sphere(stage, path+f"/{side}Glove", (x+s*.23, y-.43, 1.12), (.08, .10, .06), "cream")
    slab(stage, path+"/Gown", (x-.22, x+.22), (y-.13, y+.13), (.86, 1.50), "scrubs")
    cylinder(stage, path+"/Neck", (x, y, 1.53), .05, .07, "white")
    sphere(stage, path+"/Head", (x, y, 1.66), (.19, .21, .24), "white")
    sphere(stage, path+"/Cap", (x, y+.01, 1.735), (.20, .22, .12), "scrubs")
    slab(stage, path+"/Mask", (x-.07, x+.07), (y-.112, y-.100), (1.57, 1.66), "lightblue")


# Movable medical objects.  Each builder authors collision geometry that matches
# the object's config "size"/"bounds_offset"; purely visual parts carry no collider.

def call_button_shape(stage, path, cfg):
    cube(stage, path+"/Body", (0, 0, 0), (.07, .14, .03), "white", True)
    cylinder(stage, path+"/Button", (0, .028, .018), .017, .006, "red")
    cylinder(stage, path+"/Indicator", (0, -.036, .0165), .006, .003, "orange")


def lidded_cup_shape(stage, path, cfg):
    cylinder(stage, path+"/Body", (0, 0, 0), .042, .12, "white", True)
    cylinder(stage, path+"/Lid", (0, 0, .065), .044, .01, "teal", True)
    cylinder(stage, path+"/Straw", (.015, 0, .09), .0035, .07, "orange")


def tissue_box_shape(stage, path, cfg):
    cube(stage, path+"/Box", (0, 0, 0), (.23, .12, .085), "lightblue", True)
    cube(stage, path+"/Opening", (0, 0, .0428), (.12, .04, .002), "white")
    sphere(stage, path+"/Tissue", (0, 0, .052), (.07, .035, .03), "white")


def pill_bottle_shape(stage, path, cfg):
    cap = cfg["cap_color"]
    cylinder(stage, path+"/Body", (0, 0, 0), .021, .075, "amber", True)
    cylinder(stage, path+"/Cap", (0, 0, .0485), .023, .022, cap, True)
    cylinder(stage, path+"/Label", (0, 0, -.004), .0214, .042, "white")
    cylinder(stage, path+"/LabelStripe", (0, 0, .008), .0216, .008, cap)


def water_glass_shape(stage, path, cfg):
    cylinder(stage, path+"/Body", (0, 0, 0), .048, .12, "glass", True)
    cylinder(stage, path+"/Water", (0, 0, .0615), .044, .003, "lightblue")


def applesauce_cup_shape(stage, path, cfg):
    cylinder(stage, path+"/Cup", (0, 0, 0), .036, .05, "white", True)
    cylinder(stage, path+"/Applesauce", (0, 0, .0235), .033, .004, "cream")


def scalpel_shape(stage, path, cfg):
    # Blade toward local +Y ("blade_axis_local" in config); the handle end is local -Y.
    cube(stage, path+"/Handle", (0, -.02, 0), (.012, .125, .008), "silver", True)
    cube(stage, path+"/Blade", (0, .0625, -.0015), (.010, .04, .003), "steel", True)
    for i in range(5):
        cube(stage, path+f"/Grip{i}", (0, -.066+i*.009, .0041), (.010, .003, .0002), "metal")


def forceps_shape(stage, path, cfg):
    for i, x in enumerate((-.0045, .0045)):
        cube(stage, path+f"/Arm{i}", (x, 0, 0), (.005, .12, .005), "steel", True)
        cube(stage, path+f"/Serration{i}", (x, -.012, .0026), (.0046, .03, .0002), "metal")
    cube(stage, path+"/Heel", (0, -.054, 0), (.014, .012, .005), "steel", True)


def ring_instrument_shape(stage, path, cfg):
    """Hemostat, needle driver and (left-handed) scissors share finger rings, shanks and a box lock."""
    kind = cfg["instrument"]
    ring_y = -.080 if kind == "needle_driver" else -.062
    rings = "gold" if kind == "needle_driver" else "steel"  # gold rings mark tungsten-carbide jaws
    for side, s in (("Left", -1), ("Right", 1)):
        ring(stage, path+f"/{side}Ring", (s*.016, ring_y), .0095, .004, .005, rings)
        x0, y0, x1, y1 = s*.016, ring_y+.0115, s*.0025, -.004
        length = math.hypot(x1-x0, y1-y0)
        cube(stage, path+f"/{side}Shank", ((x0+x1)/2, (y0+y1)/2, 0), (.005, length, .005), "steel", True,
             math.degrees(math.atan2(-(x1-x0), y1-y0)))
    cube(stage, path+"/BoxLock", (0, 0, 0), (.012, .012, .006), "steel", True)
    if kind == "kelly_hemostat":
        cube(stage, path+"/Jaws", (0, .036, 0), (.006, .06, .005), "steel", True)
        for i in range(3):
            cube(stage, path+f"/Ratchet{i}", (0, ring_y+.02+i*.004, .0026), (.012, .0015, .0002), "metal")
    elif kind == "needle_driver":
        cube(stage, path+"/Jaws", (0, .030, 0), (.009, .036, .006), "steel", True)
        cube(stage, path+"/Insert", (0, .032, .0031), (.007, .028, .0002), "gold")
    else:
        mirror = -1 if kind == "left_handed_scissors" else 1
        for i, s in enumerate((-1, 1)):
            cube(stage, path+f"/Blade{i}", (s*.0018, .042, 0), (.005, .076, .003), "steel", True, mirror*s*1.5)
        if kind == "left_handed_scissors":  # visible benchmark marker for the left-handed pattern
            cube(stage, path+"/LeftHandBand", (0, -.016, 0), (.024, .006, .0062), "orange")


def blood_tube_shape(stage, path, cfg):
    cylinder(stage, path+"/Body", (0, 0, 0), .0065, .085, "glass", True)
    cylinder(stage, path+"/Cap", (0, 0, .0525), .0078, .02, cfg["cap_color"], True)
    cylinder(stage, path+"/Label", (0, 0, -.008), .0067, .045, "white")


MEDICAL_SHAPES = {"call_button": call_button_shape, "lidded_cup": lidded_cup_shape, "tissue_box": tissue_box_shape,
                  "pill_bottle": pill_bottle_shape, "applesauce_cup": applesauce_cup_shape,
                  "water_glass": water_glass_shape, "scalpel": scalpel_shape,
                  "forceps": forceps_shape, "ring_instrument": ring_instrument_shape, "blood_tube": blood_tube_shape}


def hospital_bed(stage, path, x, y):
    """Static hospital bed along +Y (head end at +Y); (x, y) is the frame's foot-end centre.

    Rail names follow the supine patient's sides: head toward +Y, so the patient's left is +X.
    """
    xform(stage, path)
    slab(stage, path+"/Frame", (x-.48, x+.48), (y, y+2.0), (.22, .45), "gray", True)
    slab(stage, path+"/Mattress", (x-.45, x+.45), (y+.03, y+1.97), (.45, .60), "white", True)
    slab(stage, path+"/Blanket", (x-.46, x+.46), (y+.03, y+1.20), (.60, .625), "lightblue")
    slab(stage, path+"/Pillow", (x-.30, x+.30), (y+1.60, y+1.90), (.60, .70), "white")
    slab(stage, path+"/Headboard", (x-.48, x+.48), (y+1.97, y+2.02), (.22, 1.00), "gray", True)
    slab(stage, path+"/Footboard", (x-.48, x+.48), (y-.03, y+.02), (.22, .78), "gray", True)
    for side, s in (("Left", 1), ("Right", -1)):
        rail = (x+s*.48, x+s*.50) if s > 0 else (x-.50, x-.48)
        slab(stage, path+f"/{side}Rail", rail, (y+1.05, y+1.80), (.62, .82), "silver")
        for j, yy in enumerate((y+.1, y+1.9)):
            cylinder(stage, path+f"/{side}Caster{j}", (x+s*.40, yy, .11), .05, .22, "metal")


def iv_pole(stage, path, x, y):
    xform(stage, path)
    cylinder(stage, path+"/Base", (x, y, .015), .24, .03, "silver")
    cylinder(stage, path+"/Pole", (x, y, .90), .012, 1.74, "silver")
    slab(stage, path+"/Hook", (x-.10, x+.10), (y-.006, y+.006), (1.76, 1.772), "silver")
    slab(stage, path+"/Bag", (x-.13, x-.03), (y-.02, y+.02), (1.52, 1.74), "glass")
    cylinder(stage, path+"/Line", (x-.08, y, 1.20), .003, .64, "clear")


def overbed(stage):
    L = CONFIG["layout"]; T = L["overbed_table"]; C = L["side_cabinet"]
    z, t, cx = T["surface_z"], T["top_thickness"], T["column_x"]
    cy = (T["y"][0]+T["y"][1])/2
    xform(stage, "/World/OverbedTable")
    slab(stage, "/World/OverbedTable/Top", T["x"], T["y"], (z-t, z), "white", True)
    slab(stage, "/World/OverbedTable/Column", (cx-.03, cx+.03), (cy-.03, cy+.03), (.03, z-t), "metal", True)
    slab(stage, "/World/OverbedTable/Foot", (cx-.05, cx+.05), (cy-.30, cy+.30), (0, .03), "metal", True)
    for i, yy in enumerate((cy-.27, cy+.27)):
        cylinder(stage, f"/World/OverbedTable/Caster{i}", (cx, yy, .02), .02, .04, "black")
    xform(stage, "/World/SideCabinet")
    cz = C["surface_z"]
    slab(stage, "/World/SideCabinet/Top", C["x"], C["y"], (cz-.02, cz), "wood", True)
    slab(stage, "/World/SideCabinet/Body", (C["x"][0]+.01, C["x"][1]-.01), (C["y"][0]+.01, C["y"][1]-.01), (0, cz-.02), "mint", True)
    slab(stage, "/World/SideCabinet/Drawer", (C["x"][0]+.03, C["x"][1]-.03), (C["y"][0]+.006, C["y"][0]+.01), (cz-.24, cz-.05), "white")
    slab(stage, "/World/SideCabinet/Handle", (sum(C["x"])/2-.06, sum(C["x"])/2+.06), (C["y"][0]+.0, C["y"][0]+.006), (cz-.13, cz-.11), "metal")
    P = L["patient"]
    seated_patient(stage, "/World/PatientArea", P["midline_x"], P["seat_front_y"])
    hospital_bed(stage, "/World/HospitalBed", -1.08, -.05)
    iv_pole(stage, "/World/IVPole", -.50, .95)
    for name, cfg in CONFIG["objects"].items(): movable(stage, name, cfg)


def medication(stage):
    L = CONFIG["layout"]; K = L["counter"]; z = K["surface_z"]
    xform(stage, "/World/Counter")
    slab(stage, "/World/Counter/Top", K["x"], K["y"], (z-.04, z), "wood", True)
    slab(stage, "/World/Counter/Cabinet", (K["x"][0]+.02, K["x"][1]-.02), (K["y"][0]+.05, K["y"][1]), (0, z-.04), "white", True)
    for i, x in enumerate((-.325, 0, .325)):
        slab(stage, f"/World/Counter/DoorGap{i}", (x-.002, x+.002), (K["y"][0]+.046, K["y"][0]+.05), (.08, z-.08), "gray")
    for i, x in enumerate((-.36, -.29, .29, .36)):
        slab(stage, f"/World/Counter/Pull{i}", (x-.006, x+.006), (K["y"][0]+.038, K["y"][0]+.05), (z-.24, z-.12), "metal")
    slab(stage, "/World/Counter/Backsplash", K["x"], (K["y"][1], K["y"][1]+.03), (z, z+.55), "mint", True)
    slab(stage, "/World/Counter/UpperCabinet", K["x"], (K["y"][1]-.30, K["y"][1]), (z+.66, z+.98), "white")
    slab(stage, "/World/Counter/ScheduleSheet", (-.16, .05), (K["y"][1]-.004, K["y"][1]), (z+.18, z+.47), "white")
    for i in range(6):
        slab(stage, f"/World/Counter/ScheduleLine{i}", (-.14, .03), (K["y"][1]-.005, K["y"][1]-.004), (z+.40-i*.035, z+.405-i*.035), "gray")
    rimmed_tray(stage, "/World/MedicationCaddy", L["medication_caddy"], "white", "gray")
    rimmed_tray(stage, "/World/ServingTray", L["serving_tray"], "teal", "teal")
    for name, cfg in CONFIG["objects"].items(): movable(stage, name, cfg)


def mayo(stage):
    L = CONFIG["layout"]; B = L["back_table"]; M = L["mayo_tray"]; N = L["neutral_zones"]
    z = B["surface_z"]
    xform(stage, "/World/BackTable")
    slab(stage, "/World/BackTable/Top", B["x"], B["y"], (z-.04, z), "drape", True)
    for i, (x, y) in enumerate(((B["x"][0]+.06, B["y"][0]+.06), (B["x"][1]-.06, B["y"][0]+.06), (B["x"][0]+.06, B["y"][1]-.06), (B["x"][1]-.06, B["y"][1]-.06))):
        slab(stage, f"/World/BackTable/Leg{i}", (x-.02, x+.02), (y-.02, y+.02), (0, z-.04), "silver", True)
    slab(stage, "/World/BackTable/DrapeFront", B["x"], (B["y"][0]-.004, B["y"][0]), (z-.36, z), "drape")
    slab(stage, "/World/BackTable/DrapeLeft", (B["x"][0]-.004, B["x"][0]), B["y"], (z-.36, z), "drape")
    slab(stage, "/World/BackTable/DrapeRight", (B["x"][1], B["x"][1]+.004), B["y"], (z-.36, z), "drape")
    xform(stage, "/World/MayoStand")
    rimmed_tray(stage, "/World/MayoStand/Tray", M, "drape", "drape")
    px, py = M["post_xy"]
    cylinder(stage, "/World/MayoStand/Post", (px, py, (M["floor_z"]-M["base_thickness"])/2), .018, M["floor_z"]-M["base_thickness"], "steel", True)
    slab(stage, "/World/MayoStand/Base", (px-.20, px+.20), (py-.32, py+.32), (0, .03), "steel", True)
    for i, (x, y) in enumerate(((px-.17, py-.29), (px+.17, py-.29), (px-.17, py+.29), (px+.17, py+.29))):
        cylinder(stage, f"/World/MayoStand/Caster{i}", (x, y, .02), .02, .04, "metal")
    for name, pad in N["pads"].items():
        slab(stage, "/World/MayoStand/NeutralZone_"+name, pad["x"], pad["y"], (M["floor_z"], N["top_z"]), "charcoal", True)
    xform(stage, "/World/OperatingTable")
    slab(stage, "/World/OperatingTable/Top", (-.15, .95), (.26, .58), (.70, .84), "drape", True)
    slab(stage, "/World/OperatingTable/Pedestal", (.30, .50), (.34, .50), (0, .70), "silver", True)
    slab(stage, "/World/OperatingTable/DrapedPatient", (-.10, .90), (.30, .54), (.84, .92), "drape")
    S = L["surgeon"]["position"]
    standing_clinician(stage, "/World/Surgeon", S[0], S[1])
    for name, cfg in CONFIG["objects"].items(): movable(stage, name, cfg)


def phlebotomy(stage):
    L = CONFIG["layout"]; K = L["counter"]; z = K["surface_z"]
    xform(stage, "/World/Counter")
    slab(stage, "/World/Counter/Top", K["x"], K["y"], (z-.04, z), "mint", True)
    slab(stage, "/World/Counter/Cabinet", (K["x"][0]+.02, K["x"][1]-.02), (K["y"][0]+.05, K["y"][1]-.02), (0, z-.04), "white", True)
    for i, x in enumerate((-.25, .25)):
        slab(stage, f"/World/Counter/Drawer{i}", (x-.22, x+.22), (K["y"][0]+.046, K["y"][0]+.05), (z-.20, z-.07), "mint")
        slab(stage, f"/World/Counter/Pull{i}", (x-.06, x+.06), (K["y"][0]+.038, K["y"][0]+.046), (z-.14, z-.125), "metal")
    tube_rack(stage, "/World/SupplyRack", L["supply_rack"], "blue")
    tube_rack(stage, "/World/DrawRack", L["draw_rack"], "teal", slot_marks=True)
    xform(stage, "/World/Supplies")
    slab(stage, "/World/Supplies/SharpsContainer", (.40, .52), (.12, .24), (z, z+.20), "red", True)
    slab(stage, "/World/Supplies/SharpsLid", (.395, .525), (.115, .245), (z+.20, z+.215), "white", True)
    slab(stage, "/World/Supplies/SharpsOpening", (.43, .49), (.15, .21), (z+.215, z+.216), "charcoal")
    slab(stage, "/World/Supplies/Tourniquet", (-.12, .10), (-.19, -.16), (z, z+.002), "lightblue")
    for i, s in enumerate((-1, 1)):  # winged (butterfly) collection set, static prop
        cube(stage, f"/World/Supplies/WingedSetWing{i}", (-.03+s*.012, .20, z+.002), (.022, .016, .002), "lightblue", yaw=s*20)
    cylinder(stage, "/World/Supplies/WingedSetHub", (-.03, .20, z+.004), .003, .03, "clear", axis="Y")
    cylinder(stage, "/World/Supplies/WingedSetTubing", (-.03, .27, z+.003), .002, .11, "clear", axis="Y")
    cylinder(stage, "/World/Supplies/NeedleHolder", (.07, .21, z+.012), .012, .09, "clear", axis="Y")
    P = L["patient"]
    seated_patient(stage, "/World/PatientArea", P["midline_x"], P["seat_front_y"], arm_board=P.get("arm_board_side"))
    for name, cfg in CONFIG["objects"].items(): movable(stage, name, cfg)


MEDICAL_SCENES = {"overbed": overbed, "medication": medication, "mayo": mayo, "phlebotomy": phlebotomy}
