"""Build optional appearance layers for four tasks, leaving native task physics intact.

All added geometry is visual scenery. Existing colliders, object masses, joints,
initial poses and scoring are inherited from the task. The character is posed
scenery; readiness is still the native explicit red/green device cue.
"""
from pathlib import Path
import math, json, os, hashlib, sys
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdLux, UsdSkel, Vt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.repository_paths import repository_path
OUT=ROOT/'presentation/scenes'
TASKS={111:'portrait_shutter_timing',18:'beverage_selection',5:'coffee_station',1:'shared_desk'}

class Scene:
    def __init__(self,task):
        self.task=task;name=TASKS[task]
        self.path=OUT/(name+'_polished.usda')
        OUT.mkdir(parents=True,exist_ok=True)
        if self.path.exists():self.path.unlink()
        self.s=Usd.Stage.CreateNew(str(self.path))
        base=repository_path('tasks/'+name+'/scenes/'+name+'_g1.usda' if task==111 else 'home_backgrounds/'+name+'_home_initial.usda', ROOT)
        self.s.GetRootLayer().subLayerPaths=[os.path.relpath(base,OUT).replace('\\','/')]
        self.s.SetDefaultPrim(self.s.GetPrimAtPath('/World'));UsdGeom.SetStageMetersPerUnit(self.s,1);UsdGeom.SetStageUpAxis(self.s,'Z')
        self.s.GetRootLayer().customLayerData={'purpose':'Appearance variant. Native physics and task scoring inherited. Added scenery is visual only.','task':task,'version':'2026-10-15-v2'}
        self.mat('Ink',(.025,.032,.04),.36)
        self.mat('Rubber',(.018,.021,.025),.8)
        self.mat('Ivory',(.83,.81,.75),.65)
        self.mat('White',(.93,.94,.93),.4)
        self.mat('Steel',(.55,.59,.62),.25,.85)
        self.mat('Brass',(.45,.30,.12),.3,.8)
        self.mat('Ceramic',(.12,.30,.29),.18)
        self.mat('Paper',(.85,.82,.72),.85)
        self.mat('Blue',(.025,.09,.18),.55)
        self.mat('Linen',(.54,.46,.37),.92)
        self.mat('Glass',(.08,.14,.18),.12,.55)
        self.mat('Glow',(.78,.83,.88),.3,0,emission=(.5,.56,.65))
        self.mat('Oak',(.48,.30,.17),.55,texture='kitchen_wood')
        self.mat('FloorOak',(.4,.28,.17),.6,texture='wood_floor')
    def mat(self,name,color,rough=.5,metal=0,texture=None,emission=None):
        p='/World/PresentationLooks/'+name
        m=UsdShade.Material.Define(self.s,p);sh=UsdShade.Shader.Define(self.s,p+'/Surface');sh.CreateIdAttr('UsdPreviewSurface')
        sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(rough);sh.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal)
        if emission:sh.CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emission))
        if texture:
            uv=UsdShade.Shader.Define(self.s,p+'/UV');uv.CreateIdAttr('UsdPrimvarReader_float2');uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
            for channel,inputname,outtype in [('diff','diffuseColor','rgb'),('rough','roughness','r')]:
                tx=UsdShade.Shader.Define(self.s,p+'/'+channel);tx.CreateIdAttr('UsdUVTexture')
                tx.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('../../home_backgrounds/textures/hd/'+texture+'_'+channel+'_4k.jpg'))
                tx.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB' if channel=='diff' else 'raw')
                tx.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat');tx.CreateInput('wrapT',Sdf.ValueTypeNames.Token).Set('repeat')
                tx.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
                sh.GetInput(inputname).ConnectToSource(tx.ConnectableAPI(),outtype)
        m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface');return m
    def bind(self,prim,name):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(self.s.GetPrimAtPath('/World/PresentationLooks/'+name)))
    def hide(self,path):
        p=self.s.GetPrimAtPath(path)
        if p:
            for child in Usd.PrimRange(p):
                if child.IsA(UsdGeom.Imageable):UsdGeom.Imageable(child).CreateVisibilityAttr('invisible')
    def box(self,path,pos,size,mat='Ink',radius=.004):
        """Rounded visual mesh inside the requested bounds; never a new collider."""
        h=np.array(size,dtype=float)/2;r=min(radius,float(h.min())*.7)
        values=[np.unique(np.r_[-v,np.linspace(-v,-v+r,4),0,np.linspace(v-r,v,4),v]) for v in h]
        points=[];normals=[];faces=[];uv=[]
        for axis in range(3):
            a,b=(axis+1)%3,(axis+2)%3
            for sign in (-1,1):
                offset=len(points);va,vb=values[a],values[b]
                for x in va:
                    for y in vb:
                        p=np.zeros(3);p[axis]=sign*h[axis];p[a]=x;p[b]=y
                        core=np.clip(p,-h+r,h-r);d=p-core;n=d/np.linalg.norm(d)
                        points.append(tuple(map(float,core+n*r)));normals.append(tuple(map(float,n)));uv.append((float(x),float(y)))
                for i in range(len(va)-1):
                    for j in range(len(vb)-1):
                        q=[offset+i*len(vb)+j,offset+(i+1)*len(vb)+j,offset+(i+1)*len(vb)+j+1,offset+i*len(vb)+j+1]
                        faces.extend(q if sign==1 else q[::-1])
        mesh=UsdGeom.Mesh.Define(self.s,path);mesh.CreatePointsAttr(points);mesh.CreateFaceVertexCountsAttr([4]*(len(faces)//4));mesh.CreateFaceVertexIndicesAttr(faces)
        mesh.CreateNormalsAttr(normals);mesh.SetNormalsInterpolation('vertex');mesh.CreateSubdivisionSchemeAttr('none')
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex').Set(uv)
        mesh.AddTranslateOp().Set(Gf.Vec3d(*pos));self.bind(mesh.GetPrim(),mat);return mesh
    def cylinder(self,path,pos,radius,height,mat='Ink',axis='Z'):
        g=UsdGeom.Cylinder.Define(self.s,path);g.CreateRadiusAttr(radius);g.CreateHeightAttr(height);g.CreateAxisAttr(axis);g.AddTranslateOp().Set(Gf.Vec3d(*pos));self.bind(g.GetPrim(),mat);return g
    def bar(self,path,a,b,r=.012,mat='Steel'):
        a=np.array(a);b=np.array(b);d=b-a;c=self.cylinder(path,(a+b)/2,r,float(np.linalg.norm(d)),mat)
        c.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0,0,1),Gf.Vec3d(*map(float,d))).GetQuat()));return c
    def curve(self,path,points,width=.003,mat='Rubber'):
        c=UsdGeom.BasisCurves.Define(self.s,path);c.CreateTypeAttr('linear');c.CreateCurveVertexCountsAttr([len(points)]);c.CreatePointsAttr(points);c.CreateWidthsAttr([width]);c.SetWidthsInterpolation('constant');self.bind(c.GetPrim(),mat);return c
    def light(self,path,eye,target,intensity=450,size=(1.5,1.5),color=(1,1,1)):
        l=UsdLux.RectLight.Define(self.s,path);l.CreateWidthAttr(size[0]);l.CreateHeightAttr(size[1]);l.CreateIntensityAttr(intensity);l.CreateColorAttr(Gf.Vec3f(*color));UsdGeom.Xformable(l).MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse());return l
    def camera(self,path,eye,target,focal=32):
        c=UsdGeom.Camera.Define(self.s,path);c.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse());c.CreateFocalLengthAttr(focal);c.CreateHorizontalApertureAttr(36);c.CreateVerticalApertureAttr(20.25);c.CreateClippingRangeAttr(Gf.Vec2f(.02,100));return c
    def replace_box(self,path,mat=None):
        old=self.s.GetPrimAtPath(path)
        if not old or not old.IsA(UsdGeom.Cube):return
        size=float(UsdGeom.Cube(old).GetSizeAttr().Get());xf=UsdGeom.Xformable(old).GetLocalTransformation()
        scale=Gf.Transform(xf).GetScale();dims=[abs(float(v)*size) for v in scale]
        newpath=str(old.GetPath())+'_Appearance';self.hide(path)
        g=self.box(newpath,(0,0,0),dims,mat or 'Ink')
        m=Gf.Matrix4d(xf)
        for i in range(3):
            row=m.GetRow(i);m.SetRow(i,Gf.Vec4d(*(float(row[j])/float(scale[i]) for j in range(4))))
        g.MakeMatrixXform().Set(m)
        if mat is None:
            targets=old.GetRelationship('material:binding').GetTargets()
            if targets:UsdShade.MaterialBindingAPI(g).Bind(UsdShade.Material(self.s.GetPrimAtPath(targets[0])))
    def mug(self):
        root='/World/Objects/Mug';p=self.s.GetPrimAtPath(root)
        if not p:return
        # Keep the original physical wall/handle bodies; replace their visible skins.
        for child in p.GetChildren():
            if child.GetName().startswith(('Wall','Handle')) or child.GetName()=='Bottom':self.hide(str(child.GetPath()))
        profile=[(.0,-.055),(.040,-.055),(.044,-.051),(.045,.050),(.043,.055),(.039,.055),(.037,.050),(.037,-.047),(.0,-.047)]
        points=[];faces=[];n=96
        for r,z in profile:
            points.extend((r*math.cos(2*math.pi*j/n),r*math.sin(2*math.pi*j/n),z) for j in range(n))
        for i in range(len(profile)-1):
            for j in range(n):faces.extend([i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j])
        mesh=UsdGeom.Mesh.Define(self.s,root+'/CeramicSurface');mesh.CreatePointsAttr(points);mesh.CreateFaceVertexCountsAttr([4]*(len(faces)//4));mesh.CreateFaceVertexIndicesAttr(faces);mesh.CreateSubdivisionSchemeAttr('catmullClark');self.bind(mesh.GetPrim(),'Ceramic')
        pts=[(.040+.043*math.sin(t),0,.036*math.cos(t)) for t in np.linspace(0,math.pi,40)]
        self.curve(root+'/RoundedHandle',pts,.014,'Ceramic')
    def finish(self):
        self.s.GetRootLayer().Save()
        return {'task':self.task,'path':str(self.path.relative_to(ROOT)),'sha256':hashlib.sha256(self.path.read_bytes()).hexdigest(),'physics':'Inherited from original task; new geometry is visual scenery'}

def studio(s):
    for p in ('/World/Subject','/World/CameraBody','/World/CameraLens','/World/CameraGlass') :s.hide(p)
    for p in ('/World/Lights/Ambient','/World/Lights/Key'):
        prim=s.s.GetPrimAtPath(p)
        if prim:prim.GetAttribute('inputs:intensity').Set(180 if p.endswith('Ambient') else 600)
    s.hide('/World/Floor')
    s.box('/World/Studio/Floor',(0,.2,-.022),(7,7,.05),'FloorOak')
    s.box('/World/Studio/Wall',(0,2.7,1.6),(7,.15,3.2),'Ivory')
    s.box('/World/Studio/LeftWall',(-2.7,.1,1.6),(.12,5.2,3.2),'Ivory')
    s.box('/World/Studio/Baseboard',(0,2.61,.065),(7,.025,.13),'White')
    s.box('/World/Studio/PortraitPlatform',(-.24,1.3,.06),(.82,.78,.12),'Linen',.012)
    for i in range(17):s.box('/World/Studio/Slats/s'+str(i),(1.22+i*.075,2.6,1.45),(.035,.045,2.5),'Oak',.003)
    # A continuous curved paper sweep.
    yz=[(.65,.008),(1.9,.008)]+[(1.9+.40*math.sin(t),.408-.40*math.cos(t)) for t in np.linspace(0,math.pi/2,16)]+[(2.3,2.7)]
    pts=[(x,y,z) for y,z in yz for x in (-1.35,.85)]
    mesh=UsdGeom.Mesh.Define(s.s,'/World/Studio/Backdrop');mesh.CreatePointsAttr(pts);mesh.CreateFaceVertexCountsAttr([4]*(len(yz)-1));mesh.CreateFaceVertexIndicesAttr([j for i in range(len(yz)-1) for j in (i*2,i*2+1,i*2+3,i*2+2)]);mesh.CreateDoubleSidedAttr(True);mesh.CreateSubdivisionSchemeAttr('none');s.bind(mesh.GetPrim(),'Linen')
    # Official rigged person, held in one relaxed static pose throughout the task.
    person=UsdGeom.Xform.Define(s.s,'/World/Studio/PortraitSubject')
    person.GetPrim().GetReferences().AddReference('../../assets/character/character.usd')
    original=person.GetLocalTransformation()
    original.SetTranslateOnly(original.ExtractTranslation()+Gf.Vec3d(-.24,1.3,.12))
    person.MakeMatrixXform().Set(original)
    # Character faces -Y in its supplied coordinates.
    skeleton=next((p for p in Usd.PrimRange(person.GetPrim()) if p.IsA(UsdSkel.Skeleton)),None)
    if skeleton:
        sk=UsdSkel.Skeleton(skeleton);joints=sk.GetJointsAttr().Get();rest=sk.GetRestTransformsAttr().Get();top=UsdSkel.Topology(joints)
        glob=UsdSkel.ConcatJointTransforms(top,rest)
        parent=top.GetParentIndices()
        posed=Vt.Matrix4dArray(rest)
        for i,name in enumerate(joints):
            if name.endswith(('L_Upperarm','R_Upperarm')):
                par=Gf.Matrix4d(glob[parent[i]]);par.SetTranslateOnly(Gf.Vec3d(0))
                delta=Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0,1,0),75 if name.endswith('L_Upperarm') else -75))
                m=Gf.Matrix4d(rest[i]);t=m.ExtractTranslation();m.SetTranslateOnly(Gf.Vec3d(0));m=m*par*delta*par.GetInverse();m.SetTranslateOnly(t);posed[i]=m
        trans,rots,scales=UsdSkel.DecomposeTransforms(posed)
        a=UsdSkel.Animation.Define(s.s,'/World/Studio/PortraitPose');a.CreateJointsAttr(joints);a.CreateTranslationsAttr(trans);a.CreateRotationsAttr(rots);a.CreateScalesAttr(scales)
        UsdSkel.BindingAPI.Apply(skeleton).CreateAnimationSourceRel().SetTargets([a.GetPath()])
    # Detailed camera shell within the existing camera body's collision envelope.
    s.box('/World/Studio/Camera/Body',(-.24,.10,1.15),(.18,.10,.12),'Ink',.012)
    s.box('/World/Studio/Camera/Grip',(-.165,.092,1.14),(.035,.106,.095),'Rubber',.012)
    s.box('/World/Studio/Camera/Hotshoe',(-.26,.105,1.216),(.035,.025,.012),'Steel',.002)
    s.box('/World/Studio/Camera/RearDisplay',(-.26,.048,1.15),(.092,.003,.061),'Glass',.004)
    s.cylinder('/World/Studio/Camera/ModeDial',(-.18,.102,1.216),.019,.012,'Ink')
    for i,(r,h,y) in enumerate([(.044,.022,.16),(.042,.022,.179),(.039,.012,.192)]):s.cylinder('/World/Studio/Camera/Lens'+str(i),(-.24,y,1.15),r,h,'Rubber' if i==1 else 'Ink','Y')
    s.cylinder('/World/Studio/Camera/Optic',(-.24,.199,1.15),.033,.003,'Glass','Y')
    for i in range(12):
        t=i*2*math.pi/12;s.bar('/World/Studio/Camera/Ridges/r'+str(i),(-.24+.042*math.cos(t),.169,1.15+.042*math.sin(t)),(-.24+.042*math.cos(t),.188,1.15+.042*math.sin(t)),.0013,'Ink')
    s.curve('/World/Studio/RemoteCable',[(-.16,.08,1.10),(-.10,.06,.83),(.05,.08,.82),(.26,.00,.82),(.27,-.18,.86),(.22,-.20,.93)],.004)
    # Two studio lamps, remote from the robot's work envelope.
    for name,x,y,z in [('Key',-1.5,.35,2.15),('Fill',1.35,.65,1.95)]:
        s.bar('/World/Studio/'+name+'/Pole',(x,y,.04),(x,y,z-.24),.015,'Steel')
        for j in range(3):
            t=j*2*math.pi/3;s.bar('/World/Studio/'+name+'/Leg'+str(j),(x,y,.25),(x+.30*math.cos(t),y+.30*math.sin(t),.025),.012,'Ink')
        yaw=math.atan2(1.3-y,-.24-x)+math.pi/2
        for part,offset,size,mat in [('Softbox',0,(.62,.15,.72),'Ink'),('Diffuser',.078,(.57,.008,.67),'Glow')]:
            pos=(x+offset*math.sin(yaw),y-offset*math.cos(yaw),z)
            geom=s.box('/World/Studio/'+name+'/'+part,pos,size,mat,.028)
            transform=Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),math.degrees(yaw)));transform.SetTranslateOnly(Gf.Vec3d(*pos));geom.MakeMatrixXform().Set(transform)
        s.light('/World/Studio/'+name+'/Emitter',(x+.09*math.sin(yaw),y-.09*math.cos(yaw),z),(-.24,1.3,1.35),500 if name=='Key' else 300,(.55,.65),(1,.94,.85))
    s.light('/World/Studio/FrontFill',(.5,-1.7,2.7),(0,.2,1),1250,(2,2))
    s.light('/World/Studio/PortraitFill',(-.5,-.5,2.25),(-.24,1.3,1.4),950,(1.3,1.3))
    s.replace_box('/World/Workbench/Top','Oak')
    s.camera('/World/Cameras/Portrait',(-.24,.198,1.15),(-.24,1.3,1.50),19)
    s.camera('/World/Cameras/Presentation',(2.6,-3.4,2.12),(-.05,.5,1.10),30)

def domestic(s):
    # Better material response on objects while retaining their original geometry.
    for prim in list(s.s.Traverse()):
        p=str(prim.GetPath())
        if p.startswith('/World/HomeSet/') and prim.IsA(UsdGeom.Cube):s.replace_box(p)
    for p in ('/World/Station/Top','/World/Desk/Top','/World/Receiver/Top'):s.replace_box(p,'Oak')
    if s.task in (1,5):s.mug()
    if s.task==5:
        machine='/World/Station/Machine/'
        for name,mat in [('Housing','Ink'),('ControlFace','Steel'),('WaterTank','Glass'),('DripTray','Steel')]:s.replace_box(machine+name,mat)
        p=s.s.GetPrimAtPath('/World/Objects/Sugar/Jar')
        if p:s.bind(p,'Ivory')
        for name in ('Lid','Knob'):
            p=s.s.GetPrimAtPath('/World/Objects/Sugar/'+name)
            if p:s.bind(p,'Oak' if name=='Lid' else 'Brass')
        for i in range(9):s.box('/World/Station/Machine/TrayRib'+str(i),(-.09+i*.022,-.119,-.151),(.003,.051,.003),'Ink',.001)
        s.camera('/World/Cameras/Presentation',(1.65,-2.1,1.82),(-.10,.0,.98),31)
    if s.task==1:
        for name,mat in [('Frame','Ink'),('Panel','Ink'),('Base','Steel'),('Stand','Steel')]:s.replace_box('/World/Desk/Monitor/'+name,mat)
        for p in ('/World/Objects/Mouse/Body','/World/Objects/Mouse/Wheel'):
            prim=s.s.GetPrimAtPath(p)
            if prim:s.bind(prim,'Ivory' if p.endswith('Body') else 'Ink')
        for child in s.s.GetPrimAtPath('/World/Objects/Notebook').GetChildren():
            if child.GetName()=='Body':s.hide(str(child.GetPath()))
            elif child.IsA(UsdGeom.Cube):s.replace_box(str(child.GetPath()),'Blue' if 'Cover' in child.GetName() else None)
        s.box('/World/Objects/Notebook/BottomCover',(0,0,-.008),(.18,.23,.002),'Blue',.001)
        s.camera('/World/Cameras/Presentation',(1.55,-2.1,1.82),(-.03,.0,.93),31)
    if s.task==18:
        for name in ('Base','Top','Left','Right'):s.replace_box('/World/Fridge/'+name,'Steel')
        s.replace_box('/World/Fridge/Back','White')
        for i in range(13):s.box('/World/Presentation/Vents/v'+str(i),(-.25+i*.042,.267,.45),(.020,.006,.055),'Ink',.003)
        s.camera('/World/Cameras/Presentation',(-1.6,-2.05,1.9),(-.02,-.1,.98),30)
    s.light('/World/Presentation/SoftFill',(.5,-1.8,2.6),(0,0,.8),180,(1.6,1.6),(1,.97,.92))

def build():
    records=[]
    for t in TASKS:
        s=Scene(t)
        (studio if t==111 else domestic)(s)
        records.append(s.finish())
        print('BUILT',records[-1]['path'],flush=True)
    (OUT.parent/'scene_manifest.json').write_text(json.dumps({'scenes':records,'limitations':['New room decor and character are visual scenery.','Character is static; the existing readiness lamp remains the only readiness input.','Physics execution must be checked in each newly rendered scene.']},indent=2))

if __name__=='__main__':build()
