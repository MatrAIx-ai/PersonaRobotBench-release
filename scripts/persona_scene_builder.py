"""Build portable rigid-body persona tasks with a common G1 robot."""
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
           "floor": (0.72, 0.76, 0.79), "glass": (0.68, 0.81, 0.86),
           "red": (0.72, 0.16, 0.14), "green": (0.18, 0.55, 0.25), "yellow": (0.92, 0.68, 0.12),
           "purple": (0.48, 0.25, 0.68)}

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

def rigid(stage, path, position, mass, orientation=(1, 0, 0, 0), disable_gravity=False):
    body = xform(stage, path, position, orientation)
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim()).CreateRigidBodyEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(mass)
    body.GetPrim().AddAppliedSchema("PhysxRigidBodyAPI")
    body.GetPrim().CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
    body.GetPrim().CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(16)
    body.GetPrim().CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(bool(disable_gravity))
    if disable_gravity:
        body.GetPrim().CreateAttribute("physxRigidBody:linearDamping", Sdf.ValueTypeNames.Float).Set(50.0)
        body.GetPrim().CreateAttribute("physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float).Set(50.0)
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
    rigid(stage,path,cfg['initial_position'],cfg['mass'],cfg.get('initial_orientation_wxyz',(1,0,0,0)),cfg.get('disable_gravity',False))
    shape=cfg['shape']
    if shape=='mug':mug_shape(stage,path)
    elif shape=='glass_cup':drink_shape(stage,path)
    elif shape=='bottle':
        cylinder(stage,path+'/Body',(0,0,-.025),.0325,.17,cfg['color'],True)
        cylinder(stage,path+'/Neck',(0,0,.075),.016,.03,cfg['color'],True)
        cylinder(stage,path+'/Cap',(0,0,.10),.018,.02,'white',True)
        cylinder(stage,path+'/LabelBand',(0,0,-.025),.0327,.085,'white')
        # Front label is a flat textured panel, facing the robot.
        label=UsdGeom.Mesh.Define(stage,path+'/Label')
        label.CreatePointsAttr([(-.023,-.033,-.063),(.023,-.033,-.063),
                                (.023,-.033,.013),(-.023,-.033,.013)])
        label.CreateFaceVertexCountsAttr([4])
        label.CreateFaceVertexIndicesAttr([0,1,2,3])
        label.CreateDoubleSidedAttr(True)
        label.CreateSubdivisionSchemeAttr('none')
        uv=UsdGeom.PrimvarsAPI(label).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex')
        uv.Set([(0,0),(1,0),(1,1),(0,1)])
        mat=UsdShade.Material.Define(stage,'/World/Looks/Label_'+name)
        shader=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.6)
        texture=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/Texture')
        texture.CreateIdAttr('UsdUVTexture')
        texture.CreateInput('file',Sdf.ValueTypeNames.Asset).Set('../assets/labels/'+name+'.png')
        texture.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
        reader=UsdShade.Shader.Define(stage,str(mat.GetPath())+'/UV')
        reader.CreateIdAttr('UsdPrimvarReader_float2')
        reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
        reader.CreateOutput('result',Sdf.ValueTypeNames.Float2)
        texture.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),'result')
        texture.CreateOutput('rgb',Sdf.ValueTypeNames.Float3)
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(),'rgb')
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
        UsdShade.MaterialBindingAPI.Apply(label.GetPrim()).Bind(mat)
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
    elif shape=='cooking_spatula':
        cylinder(stage,path+'/Handle',(0,-.02,0),.009,.25,'wood',True,'Y')
        cube(stage,path+'/Paddle',(0,.13,0),(.06,.085,.016),'silver',True)
        cube(stage,path+'/Grip',(0,-.13,0),(.025,.03,.024),'brown',True)
    elif shape=='cooking_ladle':
        cylinder(stage,path+'/Handle',(0,-.02,0),.009,.245,'wood',True,'Y')
        sphere(stage,path+'/Bowl',(0,.12,0),(.06,.06,.026),'silver')
        cube(stage,path+'/BowlCollider',(0,.12,0),(.06,.06,.026),'silver',True).CreateVisibilityAttr('invisible')
        cube(stage,path+'/Grip',(0,-.13,0),(.025,.03,.024),'brown',True)
    elif shape=='spice_jar':
        cylinder(stage,path+'/Jar',(0,0,0),.042,.11,'glass',True)
        cylinder(stage,path+'/Lid',(0,0,.056),.043,.010,cfg['color'],True)
        cube(stage,path+'/Label',(0,-.042,.010),(.070,.003,.047),cfg['color'])
        cube(stage,path+'/LabelStripe',(0,-.044,.012),(.044,.002,.008),'white')
    elif shape=='storage_container':
        width,depth,height=cfg['size']
        cube(stage,path+'/Body',(0,0,0),(width,depth,height),cfg['color'],True)
        cube(stage,path+'/Lid',(0,0,height/2+.006),(width+.012,depth+.012,.012),'black')
        # The label is on the local -Y face. Its stripe count encodes the weight rank visually.
        cube(stage,path+'/Label',(0,-depth/2-.002,0),(width*.62,.004,height*.48),'white')
        for i in range(cfg['weight_rank']):
            z=(i-(cfg['weight_rank']-1)/2)*height*.085
            cube(stage,path+f'/LabelStripe{i}',(0,-depth/2-.005,z),(width*.40,.003,height*.035),cfg['color'])
    elif shape=='drawer_divider':
        width,length,height=cfg['size']
        half=length/2
        slot_width=float(cfg.get('slot_width',.032))
        cuts=[]
        for center in sorted(cfg.get('slot_centers_local_y',[])):
            cuts.append((max(-half,center-slot_width/2),min(half,center+slot_width/2)))
        cursor=-half
        segment=0
        for lo,hi in cuts+[(half,half)]:
            if lo-cursor>.004:
                mid=(cursor+lo)/2
                cube(stage,path+f'/Segment{segment}',(0,mid,0),(width,lo-cursor,height),cfg['color'],True)
                segment+=1
            cursor=max(cursor,hi)
        # Short top bridges keep each removable divider visually continuous while the
        # collision slots remain open for a clean crossed installation.
        for i,center in enumerate(cfg.get('slot_centers_local_y',[])):
            cube(stage,path+f'/SlotBridge{i}',(0,center,height*.39),(width,slot_width,height*.22),cfg['color'])
    elif shape=='pen':
        cube(stage,path+'/Collider',(0,0,0),cfg['size'],'black',True).CreateVisibilityAttr('invisible')
        cylinder(stage,path+'/Barrel',(0,0,0),.012,cfg['size'][0]*.80,cfg['color'],False,'X')
        cylinder(stage,path+'/Cap',(-cfg['size'][0]*.45,0,0),.014,cfg['size'][0]*.10,'black',False,'X')
        cube(stage,path+'/Clip',(-cfg['size'][0]*.35,-.014,.006),(cfg['size'][0]*.24,.006,.006),'silver')
    elif shape=='marker':
        cube(stage,path+'/Collider',(0,0,0),cfg['size'],'black',True).CreateVisibilityAttr('invisible')
        cylinder(stage,path+'/Barrel',(0,0,0),.017,cfg['size'][0]*.76,cfg['color'],False,'X')
        cylinder(stage,path+'/Cap',(-cfg['size'][0]*.44,0,0),.019,cfg['size'][0]*.12,'black',False,'X')
        cylinder(stage,path+'/TipCap',(cfg['size'][0]*.44,0,0),.018,cfg['size'][0]*.10,cfg['color'],False,'X')
    elif shape=='cable':
        width,depth,height=cfg['size']
        cube(stage,path+'/Collider',(0,0,0),(width,depth,height),'black',True).CreateVisibilityAttr('invisible')
        for key,pos,size in (('Front',(0,-depth*.34,0),(width*.72,.012,.012)),
                             ('Back',(0,depth*.34,0),(width*.72,.012,.012)),
                             ('Left',(-width*.34,0,0),(.012,depth*.68,.012)),
                             ('Right',(width*.34,0,0),(.012,depth*.68,.012))):
            cube(stage,path+'/Loop'+key,pos,size,cfg['color'])
        cube(stage,path+'/Plug',(width*.43,-depth*.22,.003),(.025,.022,.016),'silver')
    elif shape=='charger':
        width,depth,height=cfg['size']
        cube(stage,path+'/Body',(0,0,0),(width,depth,height),cfg['color'],True)
        for i,x in enumerate((-.018,.018)):
            cube(stage,path+f'/Prong{i}',(x,depth*.55,.006),(.009,.025,.012),'silver')
        cube(stage,path+'/Port',(0,-depth/2-.001,.002),(.026,.003,.012),'black')
    elif shape=='keys':
        width,depth,height=cfg['size']
        cube(stage,path+'/Collider',(0,0,0),(width,depth,height),'silver',True).CreateVisibilityAttr('invisible')
        cylinder(stage,path+'/Ring',(-width*.22,0,.002),depth*.27,.006,'silver')
        for i,y in enumerate((-.018,.018)):
            cube(stage,path+f'/Key{i}',(width*.13,y,0),(width*.52,.014,.008),'silver')
            cube(stage,path+f'/Tooth{i}',(width*.38,y+.005,0),(.018,.024,.008),'silver')
    elif shape=='watch':
        width,depth,height=cfg['size']
        cube(stage,path+'/Collider',(0,0,0),(width,depth,height),'black',True).CreateVisibilityAttr('invisible')
        cube(stage,path+'/BandLeft',(-width*.31,0,0),(width*.38,depth*.30,.010),'black')
        cube(stage,path+'/BandRight',(width*.31,0,0),(width*.38,depth*.30,.010),'black')
        cube(stage,path+'/Face',(0,0,.002),(width*.34,depth*.72,height),cfg['color'])
        cube(stage,path+'/Screen',(0,0,height*.53),(width*.27,depth*.58,.002),'black')
    elif shape=='serving_cup':
        width,depth,height=cfg['size']
        cube(stage,path+'/Collider',(0,0,0),(width,depth,height),'white',True).CreateVisibilityAttr('invisible')
        cylinder(stage,path+'/Body',(0,0,-.004),min(width,depth)*.39,height*.88,cfg['color'])
        cylinder(stage,path+'/Rim',(0,0,height*.43),min(width,depth)*.41,.008,'silver')
        for key,pos,size in (('Upper',(width*.43,0,height*.22),(width*.34,.014,.014)),
                             ('Lower',(width*.43,0,-height*.18),(width*.34,.014,.014)),
                             ('Outer',(width*.58,0,.002),(.014,.014,height*.42))):
            cube(stage,path+'/Handle'+key,pos,size,cfg['color'])
    elif shape=='serving_bowl':
        width,depth,height=cfg['size']
        cube(stage,path+'/Collider',(0,0,0),(width,depth,height),'white',True).CreateVisibilityAttr('invisible')
        cylinder(stage,path+'/Base',(0,0,-height*.36),width*.34,height*.18,cfg['color'])
        for i in range(28):
            a=2*math.pi*i/28
            cube(stage,path+f'/Wall{i}',(width*.43*math.cos(a),depth*.43*math.sin(a),0),
                 (.012,.026,height*.72),cfg['color'],False,math.degrees(a))
        cylinder(stage,path+'/Inside',(0,0,height*.18),width*.36,.004,'black')
    elif shape=='serving_plate':
        width,depth,height=cfg['size']
        cylinder(stage,path+'/Plate',(0,0,0),width/2,height,cfg['color'],True)
        cylinder(stage,path+'/Inset',(0,0,height*.52),width*.36,.003,'white')
        cylinder(stage,path+'/Rim',(0,0,height*.58),width*.47,.004,'silver')
    elif shape=='snack_container':
        width,depth,height=cfg['size']
        cube(stage,path+'/Body',(0,0,0),(width,depth,height),cfg['color'],True)
        cube(stage,path+'/Lid',(0,0,height/2+.006),(width+.008,depth+.008,.012),'white')
        cube(stage,path+'/FrontLabel',(0,-depth/2-.002,.004),(width*.62,.004,height*.46),'yellow')
        cube(stage,path+'/LabelStripe',(0,-depth/2-.005,.004),(width*.38,.003,.010),'red')
    elif shape=='pegboard_hook':
        width,depth,height=cfg['size']
        cube(stage,path+'/Collider',(0,0,0),(width,depth,height),'metal',True).CreateVisibilityAttr('invisible')
        cube(stage,path+'/Back',(0,depth*.22,0),(width*.72,depth*.20,height),'metal')
        cube(stage,path+'/Peg',(0,-depth*.10,height*.20),(width*.24,depth*.62,height*.20),'silver')
        cube(stage,path+'/Lip',(0,-depth*.39,height*.34),(width*.58,depth*.16,height*.42),cfg['color'])
    elif shape in ('workshop_hammer','workshop_wrench','workshop_pliers','workshop_screwdriver','tape_measure'):
        width,depth,height=cfg['size']
        cube(stage,path+'/Collider',(0,0,0),(width,depth,height),'black',True).CreateVisibilityAttr('invisible')
        if shape=='workshop_hammer':
            cube(stage,path+'/Handle',(0,0,-height*.12),(width*.28,depth*.62,height*.76),'wood')
            cube(stage,path+'/Head',(0,0,height*.36),(width,depth,height*.22),'metal')
            cube(stage,path+'/Claw',(width*.36,0,height*.25),(width*.24,depth*.72,height*.16),'silver',False,18)
        elif shape=='workshop_wrench':
            cube(stage,path+'/Shaft',(0,0,0),(width*.34,depth*.55,height*.72),'silver')
            cylinder(stage,path+'/Ring',(0,0,-height*.40),width*.45,depth*.55,'metal',False,'Y')
            cube(stage,path+'/JawBase',(0,0,height*.38),(width*.82,depth*.55,height*.16),'silver')
            for side,x in (('L',-width*.38),('R',width*.38)):
                cube(stage,path+'/Jaw'+side,(x,0,height*.45),(width*.20,depth*.55,height*.25),'silver')
        elif shape=='workshop_pliers':
            for side,x,color in (('L',-width*.18,'red'),('R',width*.18,'black')):
                cube(stage,path+'/Handle'+side,(x,0,-height*.23),(width*.28,depth*.65,height*.52),color)
                cube(stage,path+'/Jaw'+side,(x*.45,0,height*.30),(width*.18,depth*.52,height*.40),'silver')
            cylinder(stage,path+'/Pivot',(0,-depth*.34,.02),width*.22,depth*.16,'metal',False,'Y')
        elif shape=='workshop_screwdriver':
            cylinder(stage,path+'/Grip',(0,0,-height*.28),width*.43,height*.42,cfg['color'])
            cylinder(stage,path+'/Shaft',(0,0,height*.16),width*.12,height*.48,'silver')
            cube(stage,path+'/Tip',(0,0,height*.46),(width*.12,depth*.35,height*.10),'metal')
        else:
            cube(stage,path+'/Case',(0,0,0),(width,depth,height),cfg['color'])
            cube(stage,path+'/Face',(0,-depth*.51,0),(width*.72,.004,height*.65),'yellow')
            cube(stage,path+'/Tape',(width*.58,0,0),(width*.22,depth*.28,height*.16),'silver')
            cube(stage,path+'/Lock',(0,-depth*.54,height*.28),(width*.25,.006,height*.13),'black')
    else:raise ValueError(shape)
    xform(stage,path+'/GraspHint')


def dining(stage):
    # 0.80 m deep (y -0.40..0.40): the robot can walk around to the diner's side (y > 0.62) and
    # set the place at y=0.21; the plate sits in that place setting.
    table(stage,'/World/DiningTable',(0,0,0),1.62,.80,.78)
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


def kitchen(stage):
    # A 0.62 m deep counter (front edge y=-0.45): the holder and the spice rack stay within the
    # G1's reach from beside the open drawer; the stove stands against the backsplash.
    front,depth=-.45,.62
    cy=front+depth/2
    table(stage,'/World/KitchenCounter',(0,cy,0),1.8,depth,.80)
    cube(stage,'/World/KitchenCounter/Backsplash',(0,depth/2+.02,1.075),(1.82,.035,.55),'white',True)
    for side,x in (('Left',-.64),('Right',.64)):
        cube(stage,f'/World/KitchenCounter/{side}Cabinet',(x,front+.06-cy,.43),(.45,.025,.60),'white',True)
        cube(stage,f'/World/KitchenCounter/{side}Pull',(x+.13,front+.03-cy,.54),(.03,.03,.10),'metal')
    # Fixed stove on the left side of the counter.
    xform(stage,'/World/Stove',(-.59,0,0))
    cube(stage,'/World/Stove/Top',(0,0,.812),(.42,.34,.024),'black',True)
    for i,x in enumerate((-.10,.10)):
        cylinder(stage,f'/World/Stove/Burner{i}',(x,.015,.826),.075,.005,'metal')
        cylinder(stage,f'/World/Stove/BurnerCenter{i}',(x,.015,.830),.032,.003,'black')
    for i,x in enumerate((-.13,0,.13)):
        cylinder(stage,f'/World/Stove/Knob{i}',(x,-.14,.832),.017,.008,'silver')
    # Open, stationary divided crock next to the stove. Two slots retain vertical utensils
    # below the release wrist height while keeping free rigid bodies separated.
    xform(stage,'/World/UtensilHolder',(-.20,-.30,0))
    cube(stage,'/World/UtensilHolder/Base',(0,0,.804),(.201,.112,.008),'white',True)
    for key,x in (('LeftWall',-.087),('Divider',0),('RightWall',.087)):
        cube(stage,'/World/UtensilHolder/'+key,(x,0,.9055),(.027,.112,.203),'white',True)
    for key,y in (('FrontWall',-.053),('BackWall',.053)):
        cube(stage,'/World/UtensilHolder/'+key,(0,y,.9055),(.201,.006,.203),'white',True)
    # The cutlery drawer is already open and fixed, pulled clear of the counter overhang with
    # low sides so utensils descend vertically and the robot can stand beside it.
    xform(stage,'/World/Drawer',(0,-.68,0))
    cube(stage,'/World/Drawer/Bottom',(0,0,.577),(.38,.41,.026),'wood',True)
    for i,x in enumerate((-.19,.19)):
        cube(stage,f'/World/Drawer/Side{i}',(x,0,.596),(.02,.41,.024),'wood',True)
    for key,y in (('Front',-.205),('Back',.205)):
        cube(stage,'/World/Drawer/'+key,(0,y,.596),(.40,.02,.024),'wood',True)
    cube(stage,'/World/Drawer/Pull',(0,-.222,.596),(.12,.025,.025),'metal')
    # A low rack marks the left-to-right ordering area; jars rest on the counter.
    xform(stage,'/World/SpiceRack')
    cube(stage,'/World/SpiceRack/Back',(.40,-.03,.86),(.64,.025,.12),'wood',True)
    for i,x in enumerate((.18,.40,.62)):
        cube(stage,f'/World/SpiceRack/Slot{i}',(x,-.13,.802),(.11,.11,.003),'metal')
    for name,cfg in CONFIG['objects'].items():movable(stage,name,cfg)


def beverage(stage):
    # Open-front refrigerated display. The shelf is within the G1 work area.
    xform(stage,'/World/Fridge')
    cube(stage,'/World/Fridge/Base',(0,.14,.40),(.84,.42,.80),'metal',True)
    cube(stage,'/World/Fridge/Shelf',(0,.14,.82),(.80,.38,.04),'white',True)
    cube(stage,'/World/Fridge/Back',(0,.34,1.02),(.84,.04,.44),'white',True)
    for side,x in (('Left',-.41),('Right',.41)):
        cube(stage,'/World/Fridge/'+side,(x,.14,1.02),(.02,.42,.44),'metal',True)
    cube(stage,'/World/Fridge/Top',(0,.14,1.25),(.84,.42,.04),'metal',True)
    cube(stage,'/World/Fridge/LightStrip',(0,.29,1.22),(.70,.025,.015),'white')
    table(stage,'/World/Receiver',(.30,-.35,0),.24,.32,.805)
    cube(stage,'/World/Receiver/Pad',(0,0,.8125),(.20,.28,.015),'teal',True)
    for name,cfg in CONFIG['objects'].items():movable(stage,name,cfg)


def container_stacking(stage):
    surface=CONFIG['stacking']['surface_z']
    # A long, shallow (2.2 x 0.44 m) storage shelf against the backboard. The containers wait in
    # one row along its front edge and are stacked in the middle of that same row, so even the top
    # of a four-high stack stays within the robot's reach.
    table(stage,'/World/StorageTable',(0,-.13,0),2.2,.44,surface)
    # Children of /World/StorageTable are placed in its frame, 0.13 m behind the world origin: the
    # backboard stands on the shelf's back edge (world y 0.055 to 0.09) and the guides lie under
    # the stacks (world y -0.15).
    cube(stage,'/World/StorageTable/Backboard',(0,.2025,surface+.28),(2.22,.035,.58),'white',True)
    cube(stage,'/World/StorageTable/LeftStackGuide',(-.24,-.02,surface+.002),(.25,.25,.004),'teal')
    cube(stage,'/World/StorageTable/RightStackGuide',(.24,-.02,surface+.002),(.25,.25,.004),'orange')
    cube(stage,'/World/StorageTable/CompactStackGuide',(0,-.02,surface+.004),(.23,.23,.003),'white')
    for name,cfg in CONFIG['objects'].items():movable(stage,name,cfg)


def drawer_organizer(stage):
    cfg=CONFIG['drawer']
    surface=float(cfg['table_surface_z'])
    floor=float(cfg['floor_z'])
    cy=float(cfg['center_y'])
    # A 2.15 x 0.65 m desk. The organizer (0.45 m deep between its walls) sits flush with the
    # desk's front edge so the robot standing at the desk reaches every compartment.
    table(stage,'/World/OrganizerTable',(-.075,-.165,0),2.15,.65,surface)
    # The drawer is fixed open. Its low front lip keeps every compartment visible
    # from the user's side (negative Y), while the other walls retain loose items.
    xform(stage,'/World/Drawer')
    cube(stage,'/World/Drawer/Bottom',(0,cy,floor-.012),(.92,.46,.024),'wood',True)
    cube(stage,'/World/Drawer/LeftWall',(-.47,cy,floor+.055),(.025,.50,.11),'wood',True)
    cube(stage,'/World/Drawer/RightWall',(.47,cy,floor+.055),(.025,.50,.11),'wood',True)
    cube(stage,'/World/Drawer/BackWall',(0,cy+.2375,floor+.055),(.96,.025,.11),'wood',True)
    cube(stage,'/World/Drawer/FrontLip',(0,cy-.2375,floor+.025),(.96,.025,.05),'wood',True)
    cube(stage,'/World/Drawer/Handle',(0,cy-.2625,floor+.018),(.18,.025,.024),'metal')
    # The pale staging zones (items left of the drawer, dividers right of it) communicate
    # that the initial drawer itself is empty.
    cube(stage,'/World/OrganizerTable/ItemStaging',(-.815,-.245,surface+.002),(.62,.30,.004),'white')
    cube(stage,'/World/OrganizerTable/DividerStaging',(.66,cy,surface+.002),(.19,.46,.004),'white')
    for i,x in enumerate((.58,.66,.74)):
        cube(stage,f'/World/OrganizerTable/DividerSlot{i}',(x,cy,surface+.004),(.025,.44,.006),'metal')
    for name,obj_cfg in CONFIG['objects'].items():movable(stage,name,obj_cfg)


def serving_tray_loading(stage):
    # The tray center sits at y=0.02, inside the G1's front-reach envelope: the heavy band
    # (0.16 m around the center) and every reference goal land in the reachable front strip
    # (place targets measured reachable to y~0.05-0.07 across the full tray width), with the
    # back rim at y=0.40 still on the 1.10 m table (y -0.45..0.65).
    cfg=CONFIG['tray']
    table_surface=float(cfg['table_surface_z'])
    tray_surface=float(cfg['surface_z'])
    tray_center_y=float(cfg['center_xy'][1])
    table(stage,'/World/ServingTable',(0,.10,0),1.62,1.10,table_surface)
    # The tray is open toward the user at negative Y. A low continuous rim retains
    # objects without hiding the front-access arrangement in the overview camera.
    xform(stage,'/World/ServingTray')
    cube(stage,'/World/ServingTray/Base',(0,tray_center_y,tray_surface-.012),(.98,.68,.024),'wood',True)
    cube(stage,'/World/ServingTray/LeftRim',(-.50,tray_center_y,tray_surface+.035),(.025,.72,.07),'metal',True)
    cube(stage,'/World/ServingTray/RightRim',(.50,tray_center_y,tray_surface+.035),(.025,.72,.07),'metal',True)
    cube(stage,'/World/ServingTray/BackRim',(0,tray_center_y+.36,tray_surface+.035),(1.02,.025,.07),'metal',True)
    cube(stage,'/World/ServingTray/FrontRim',(0,tray_center_y-.36,tray_surface+.018),(1.02,.025,.036),'metal',True)
    for side,x in (('Left',-.57),('Right',.57)):
        cube(stage,f'/World/ServingTray/{side}Handle',(x,tray_center_y,tray_surface+.025),(.14,.045,.032),'black',True)
    # The staging strip stays in front of the front rim on the table.
    cube(stage,'/World/ServingTable/StagingArea',(0,-.41,table_surface+.002),(1.28,.08,.004),'white')
    cube(stage,'/World/ServingTray/CenterMarker',(0,tray_center_y,tray_surface+.002),(.035,.035,.004),'teal')
    for name,obj_cfg in CONFIG['objects'].items():movable(stage,name,obj_cfg)


def tool_pegboard_setup(stage):
    board=CONFIG['pegboard']
    table(stage,'/World/Workbench',(0,-.83,0),2.36,.44,board['workbench_surface_z'])
    xform(stage,'/World/Pegboard')
    center_z=(board['bounds_xz']['min'][1]+board['bounds_xz']['max'][1])/2
    width=board['bounds_xz']['max'][0]-board['bounds_xz']['min'][0]
    height=board['bounds_xz']['max'][1]-board['bounds_xz']['min'][1]
    cube(stage,'/World/Pegboard/Panel',(0,board['surface_y'],center_z),(width+.12,.055,height+.12),'wood',True)
    cube(stage,'/World/Pegboard/FrameTop',(0,board['surface_y']-.035,center_z+height/2+.075),(width+.24,.055,.06),'metal')
    cube(stage,'/World/Pegboard/FrameBottom',(0,board['surface_y']-.035,center_z-height/2-.075),(width+.24,.055,.06),'metal')
    for side,x in (('Left',-width/2-.09),('Right',width/2+.09)):
        cube(stage,'/World/Pegboard/Frame'+side,(x,board['surface_y']-.035,center_z),(.06,.055,height+.18),'metal')
    z0=board['bounds_xz']['min'][1]+.06
    dz=(height-.12)/6
    for row in range(7):
        z=round(z0+row*dz,4)
        for col,x in enumerate((-.70,-.525,-.35,-.175,0,.175,.35,.525,.70)):
            cylinder(stage,f'/World/Pegboard/Hole_{row}_{col}',(x,board['surface_y']-.032,z),.012,.008,'black',False,'Y')
    cube(stage,'/World/Workbench/HookStaging',(-.78,.16,board['workbench_surface_z']+.003),(.72,.16,.006),'white')
    cube(stage,'/World/Workbench/ToolStaging',(.42,.13,board['workbench_surface_z']+.003),(1.44,.16,.006),'white')
    for name,obj_cfg in CONFIG['objects'].items():movable(stage,name,obj_cfg)


def camera(stage,path,eye,target,up=(0,0,1)):
    cam = UsdGeom.Camera.Define(stage,path)
    cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(*up)).GetInverse())
    cam.CreateFocalLengthAttr(35)
    cam.CreateClippingRangeAttr(Gf.Vec2f(.01,100))

def build_environment(scene_builder=None):
    OUT.mkdir(exist_ok=True)
    stage = Usd.Stage.CreateNew(str(OUT/(CONFIG["scene_name"]+".usda")))
    world = xform(stage,"/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage,"Z")
    UsdGeom.SetStageMetersPerUnit(stage,1)
    stage.SetTimeCodesPerSecond(120)
    stage.GetRootLayer().customLayerData = {"task_id": CONFIG["task_id"], "instruction": CONFIG["instruction"],
        "initial_state": "Identical for every persona; preferences supplied by the task adapter."}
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
    builder = scene_builder or {"dining":dining,"bedside":bedside,"handover":handover,"living":living,"kitchen":kitchen,"beverage":beverage,
     "container_stacking":container_stacking,"drawer_organizer":drawer_organizer,
     "serving_tray_loading":serving_tray_loading,
     "tool_pegboard_setup":tool_pegboard_setup}[CONFIG["task_type"]]
    builder(stage)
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
    # The flat block above becomes real surfaces (metal, glass, textured wood and floor).
    from scripts.upgrade_legacy_looks import upgrade
    upgrade(stage)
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
    robot.GetPrim().GetReferences().AddReference(CONFIG.get("robot_asset", "../assets/vendor/Isaac/Robots/Unitree/G1/g1.usd"))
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

def build(root, scene_builder=None):
    configure(root)
    build_environment(scene_builder)
    compose_robot()
    for persona in read_config("personas.json"):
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
